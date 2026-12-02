#!/bin/bash
# Disaggregated LTX-2 W4A8 in ONE container, sequential roles, .bin hand-off.
# encoder (Gemma only) -> embeds.bin -> denoiser (DiT only) -> latents.bin ->
# decoder (VAE only) -> mp4. Each `sglang generate` is a separate process that
# dies before the next, so only ONE component is resident at a time (RAM+VRAM
# minimized -> 1080p unblocked, no cgroup thrash).
set -euo pipefail

MODEL="${MODEL:-/data/spike/ltx-2.5-local}"
W4A8="${W4A8:-/data/ltx/w4a8/ltx-2.5-22b-distilled-transformer_W4A8_Mixed.safetensors}"
PROMPT="${PROMPT:-A single colossal bioluminescent jellyfish drifts through a deep ocean trench, slow steady push.}"
WIDTH="${WIDTH:-832}"; HEIGHT="${HEIGHT:-480}"; FRAMES="${FRAMES:-49}"
STEPS="${STEPS:-8}"; SEED="${SEED:-42}"
OUT="${OUT:-/data/spike/out/optimized}"
TMP="${TMP:-/data/spike/out/tmp_$$}"
mkdir -p "$TMP" "$(dirname "$OUT")"
trap 'rm -f "$TMP"/embeds.bin "$TMP"/latents.bin; rmdir "$TMP" 2>/dev/null || true' EXIT

COMMON=(
  --model-path="$MODEL" --model-id=LTX-2.5-Diffusers
  --transformer-weights-path="$W4A8"
  --prompt="$PROMPT" --width="$WIDTH" --height="$HEIGHT" --num-frames="$FRAMES"
  --num-inference-steps="$STEPS" --seed="$SEED" --num-gpus=1
  --cpu-offload-components connectors vae vocoder audio_vae
)

# IMAGE / IMAGE_LAST : conditionnement image. Le VAE encode dans le rôle DENOISER —
# le seul qui le charge en disagg (cf. 1a3f75ca90) — pic mesuré ~5 GiB à 640x640x49,
# encode compris. Vide = texte pur, comportement inchangé.
#
# L'ORDRE porte la sémantique : _get_ltx2_condition_spans ancre l'image 0 au span de
# tokens 0 (première frame) et l'image 1 à seq_len - num_img_tokens (la dernière).
# Au-delà de deux, le pipeline lève. IMAGE_LAST sans IMAGE n'a donc aucun sens : la
# seule image fournie serait ancrée à la frame 0.
if [ -n "${IMAGE:-}" ]; then
  if [ -n "${IMAGE_LAST:-}" ]; then
    COMMON+=(--image-path "$IMAGE" "$IMAGE_LAST")
    echo "conditionnement : début=$IMAGE  fin=$IMAGE_LAST"
  else
    COMMON+=(--image-path "$IMAGE")
    echo "conditionnement : début=$IMAGE"
  fi
elif [ -n "${IMAGE_LAST:-}" ]; then
  echo "IMAGE_LAST sans IMAGE : ignoré (une image seule est ancrée à la frame 0)" >&2
fi

# DIT_OFFLOAD=1 (défaut) : layerwise offload du DiT (stream, VRAM mini, mais RAM
#   CPU pinned/mapped → sujet au bug cgroup). DIT_OFFLOAD=0 : DiT RÉSIDENT en VRAM
#   (rentre en disagg car le denoiser est seul ; pas de RAM CPU → esquive le bug
#   cgroup, et plus rapide car zéro H2D). N'affecte que le denoiser (seul à charger
#   le transformer ; encoder/decoder le skippent).
DIT_OFFLOAD="${DIT_OFFLOAD:-1}"
if [ "$DIT_OFFLOAD" = "1" ]; then
  COMMON+=(--dit-layerwise-offload --dit-offload-prefetch-size 0)
fi

# SageAttention sur le DENOISER (attention quantifiée/fusionnée). MESURÉ ~36%
# plus rapide à 1920x1088x121 (15424 -> 9803 ms/step), qualité préservée ; le
# gain croît avec la durée (attention O(N²)). Le paquet compilé (2.2.0, cu130/
# sm89) vit sur le PVC en /data/sage-pkgs → exposé via PYTHONPATH. Sans lui,
# sglang retombe silencieusement sur Flash Attention. SAGE=0 pour couper.
SAGE="${SAGE:-1}"
SAGE_PKGS="${SAGE_PKGS:-/data/sage-pkgs}"
SAGE_ARGS=()
if [ "$SAGE" = "1" ] && [ -d "$SAGE_PKGS" ]; then
  export PYTHONPATH="$SAGE_PKGS${PYTHONPATH:+:$PYTHONPATH}"
  SAGE_ARGS=(--attention-backend sage_attn)
  echo "SageAttention ON (denoiser) — PYTHONPATH=$SAGE_PKGS"
elif [ "$SAGE" = "1" ]; then
  echo "SAGE=1 mais $SAGE_PKGS absent → Flash Attention (installer SageAttention sur le PVC)"
fi

# Per-role extra flags, appended AFTER COMMON so they override it (argparse:
# last wins). E.g. keep DiT layers resident instead of
# re-streaming all 48 every step:
#   EXTRA_DENOISER="--dit-layerwise-resident-layers 40 --dit-offload-prefetch-size 2"
# Word-split on purpose (these are CLI flags, no globs).
EXTRA_ENCODER="${EXTRA_ENCODER:-}"
EXTRA_DENOISER="${EXTRA_DENOISER:-}"
EXTRA_DECODER="${EXTRA_DECODER:-}"

# wall-clock (load + inference) per role; `SECONDS` resets before each.
echo "=================== [1/3] ENCODER (Gemma only) ==================="
SECONDS=0
SOMA_DUMP_PAYLOAD="$TMP/embeds.bin" \
  sglang generate --disagg-role encoder "${COMMON[@]}" \
  --layerwise-offload-components text_encoder $EXTRA_ENCODER
ENC_WALL=$SECONDS

echo "=================== [2/3] DENOISER (DiT only) ==================="
SECONDS=0
SOMA_LOAD_PAYLOAD="$TMP/embeds.bin" SOMA_DUMP_PAYLOAD="$TMP/latents.bin" \
  sglang generate --disagg-role denoiser "${COMMON[@]}" "${SAGE_ARGS[@]}" $EXTRA_DENOISER
DEN_WALL=$SECONDS

echo "=================== [3/3] DECODER (VAE only) -> mp4 ==================="
SECONDS=0
SOMA_LOAD_PAYLOAD="$TMP/latents.bin" \
  sglang generate --disagg-role decoder "${COMMON[@]}" \
  --output-file-path="$OUT" --save-output $EXTRA_DECODER
DEC_WALL=$SECONDS

echo "=== DONE: ${OUT}.mp4 — encoder ${ENC_WALL}s, denoiser ${DEN_WALL}s, decoder ${DEC_WALL}s ==="
