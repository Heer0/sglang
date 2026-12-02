# LTX-2.5 W4A8 — runner désagrégé (Soma)

Génération vidéo LTX-2.5 (transformer W4A8, 22B audio+vidéo) sur **une seule
RTX 4080 16 Go** : les rôles `encoder → denoiser → decoder` s'enchaînent dans un
conteneur, chacun dans son propre process `sglang generate` qui meurt avant le
suivant. **Un seul composant résident à la fois**, hand-off par fichier `.bin`.

Script : [`generated_optimized.sh`](./generated_optimized.sh) · image :
[`Dockerfile.soma`](./Dockerfile.soma)

## Ce que le fork ajoute à sglang

| Ajout | Où |
|---|---|
| Mode fichier : un rôle `--disagg-role` tourne seul, lit `SOMA_LOAD_PAYLOAD` et écrit `SOMA_DUMP_PAYLOAD` au lieu du transport ZMQ | `runtime/disaggregation/soma_payload_io.py` (+ 2 branchements dans `scheduler_mixin.py` et `managers/scheduler.py`) |
| Conditionnement image (i2v) exécuté dans le rôle denoiser, le seul qui charge le VAE | `LTX2ImageEncodingStage.role_affinity` |
| Chunking du FFN du DiT (`SOMA_FFN_CHUNK`) pour borner le pic d'activations | `LTX2FeedForward` |

Le reste (chargement des checkpoints Comfy W4A8, encodeur Gemma-4, budget mémoire
sous cgroup, NATTEN, CRF du mp4) vient de sglang upstream.

## Prérequis

```bash
export PVC=/var/lib/rancher/k3s/storage/pvc-716616bd-568b-45a2-badd-1b1541e7d93f_soma_soma-video-ltx-cache
```

- **Image** : `sglang-fork:spike`, à reconstruire avec `Dockerfile.soma` quand le
  fork est resynchronisé sur upstream (les kernels compilés viennent de l'image de base).
- **Modèle** : `$PVC/spike/ltx-2.5-local` ; transformer
  `$PVC/ltx/w4a8/ltx-2.5-22b-distilled-transformer_W4A8_Mixed.safetensors`.

## Commande de base

```bash
sudo k3s ctr -n k8s.io run --rm --gpus 0 --memory-limit 32212254720 \
  --env HF_HUB_OFFLINE=1 \
  --env HOME=/data/spike --env HF_HOME=/data/huggingface \
  --env SOMA_FFN_CHUNK=1024 \
  --env SGLANG_DIFFUSION_TEST_CAP_DEVICE_MEMORY_GIB=14.5 \
  --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  --env OUT=/data/spike/out/optimized --env WIDTH=640 --env HEIGHT=480 --env FRAMES=121 \
  --env PROMPT="A colossal bioluminescent jellyfish drifts through a deep ocean trench, slow steady push." \
  --mount type=bind,src=$PVC,dst=/data,options=rbind:rw \
  --mount type=bind,src=/home/heero/Projects/sglang/python/sglang,dst=/sgl-workspace/sglang/python/sglang,options=rbind:ro \
  --mount type=bind,src=/home/heero/Projects/sglang/docker/generated_optimized.sh,dst=/generated_optimized.sh,options=rbind:ro \
  docker.io/library/sglang-fork:spike ltxopt bash /generated_optimized.sh
```

## Options (variables d'env)

| Variable | Défaut | Rôle |
|---|---|---|
| `WIDTH` / `HEIGHT` | `832` / `480` | résolution |
| `FRAMES` | `49` | nombre de frames (le vrai coût mémoire, plus que la réso) |
| `STEPS` | `8` | steps de denoise — figé à 8 sur le distillé |
| `SEED` | `42` | graine |
| `PROMPT` | méduse | prompt |
| `IMAGE` / `IMAGE_LAST` | vide | image de première frame / de dernière frame (i2v) |
| `OUT` | `/data/spike/out/optimized` | chemin de sortie (sans `.mp4`) |
| `DIT_OFFLOAD` | `1` | `0` = DiT résident en VRAM au lieu du streaming couche par couche |
| `SAGE` | `1` | SageAttention sur le denoiser si `/data/sage-pkgs` existe |
| `SOMA_FFN_CHUNK` | `0` | tokens par chunk de FFN ; `0` = pas de chunking |
| `EXTRA_ENCODER` / `EXTRA_DENOISER` / `EXTRA_DECODER` | vide | flags CLI ajoutés à un rôle (passés après les communs, donc prioritaires) |

Exemples :

```bash
  --env WIDTH=1920 --env HEIGHT=1088 --env FRAMES=121           # haute résolution
  --env IMAGE=/data/in/first.png --env IMAGE_LAST=/data/in/last.png
  --env EXTRA_DECODER="--use-diffusion-decoder"                 # décodeur de diffusion (NATTEN requis)
```

## Notes

- Valider une sortie en extrayant une frame, pas sur la seule présence du mp4 :
  `ffmpeg -y -i $OUT.mp4 -vf "select=eq(n\,30)" -vframes 1 ${OUT}_f30.png`.
- `--memory-limit` sert de garde-fou : un runaway est OOM-killé au lieu de figer la machine.
- Décodeur de diffusion : poids dans `$PVC/ltx-components/diffusion_decoder/` et entrée
  `diffusion_decoder` dans `model_index.json` ; `pip install natten` dans l'image.
- SageAttention : mesuré −36 % par step à 1920×1088×121 (15424 → 9803 ms), gain
  négligeable sur clip court. Sans le paquet, sglang retombe sur Flash Attention.
