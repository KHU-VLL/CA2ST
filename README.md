# [CA<sup>2</sup>ST: Cross-Attention in Audio, Space, and Time for Holistic Video Recognition](https://www.computer.org/csdl/journal/tp/5555/01/11224949/)

This repository is the official implementation of the "CA<sup>2</sup>ST: Cross-Attention in Audio, Space, and Time for Holistic Video Recognition" (**IEEE TPAMI**)
- CA<sup>2</sup>ST extends our previous work, [**CAST: Cross-Attention in Space and Time for Video Action Recognition**](https://github.com/KHU-VLL/CAST) ([NeurIPS 2023](https://neurips.cc/virtual/2023/poster/70748)), by introducing an additional **audio expert** and cross-attention across **audio, space, and time**.

[![Journal](https://img.shields.io/badge/TPAMI-yellow)](https://www.computer.org/csdl/journal/tp/)
[![arXiv](https://img.shields.io/badge/arXiv-2503.23447-red)](https://arxiv.org/abs/2503.23447)

![CA2ST Framework](figs/CA2ST.png)
<!-- ![Website Status](https://img.shields.io/website?url=https://jong980812.github.io/CAST.github.io/)<br> -->
<!-- ![GitHub issues](https://img.shields.io/github/issues-raw/joohyun7u/CA2ST) -->
<!-- ![GitHub closed issue](https://img.shields.io/github/issues-closed/joohyun7u/CA2ST)<br> -->



# Installation (uv)

We recommend using **uv** for reproducible environment setup.

### 1) Create a virtual environment
```bash
uv venv --python 3.12
source .venv/bin/activate
```

### 2) Install dependencies
```bash
uv sync
```

<!-- ### 3) (Optional) Verify DeepSpeed installation
```bash
ds_report
``` -->

> **Note.** This repository uses PyTorch/DeepSpeed/Triton. If you run into CUDA- or compiler-related build issues, please check your CUDA driver/toolkit setup and install system dependencies accordingly.



# Data Preparation

We evaluate CA2ST on **10 datasets** spanning spatio-temporal and audio-visual benchmarks.

### Spatio-temporal (visual-only) benchmarks
- [**EPIC-KITCHENS-100 (EK100)**](https://epic-kitchens.github.io/2025)
- [**Something-Something V2 (SSV2)**](https://www.qualcomm.com/developer/software/something-something-v-2-dataset)
- [**Kinetics-400 (K400)**](https://deepmind.com/research/open-source/kinetics) or [OpenDataLab](https://opendatalab.com/OpenMMLab/Kinetics-400)
- [**ActivityNet**](http://activity-net.org/)
- [**HD-EPIC**](https://hd-epic.github.io/index#download)

### Audio-visual benchmarks
- [**EPIC-SOUNDS**](https://epic-kitchens.github.io/epic-sounds/)
- [**UCF-101**](https://www.crcv.ucf.edu/data/UCF101.php)
- [**VGG-Sound**](https://www.robots.ox.ac.uk/~vgg/data/vggsound/)
- [**KineticsSound**](https://deepmind.com/research/open-source/kinetics)
- [**HD-EPIC-SOUNDS**](https://hd-epic.github.io/index#download)



<!-- TODO (optional): 일부 데이터셋/스플릿/전처리 스크립트는 추후 공개로 전환할 수 있음. (예: HD-EPIC, HD-EPIC-SOUNDS 관련 파일) -->
<!-- TODO (optional): 각 데이터셋별 디렉토리 구조 예시 + 경로 설정 가이드 추가 -->



# Expert Model Preparation

CA2ST uses frozen expert encoders and learns lightweight modules on top.

- **Spatial expert (CLIP)**: use the official CLIP ViT-B/16 weights.
- **Temporal expert (VideoMAE)**: use pretrained VideoMAE weights (dataset-specific).
- **Audio expert (AST)**: use the official AST pretrained weights.

Download the expert checkpoints and set their paths in your training/evaluation scripts (e.g., `CLIP_PATH`, `VMAE_PATH`, `AST_PATH`).

<!-- TODO: 정확한 다운로드 링크/체크포인트 파일명/해시 및 경로 예시를 정리해서 여기에 추가 -->



# Fine-tuning

We provide multiple training scripts and configurations under [`scripts/`](scripts/).

Please refer to:
- [`scripts/README.md`](scripts/README.md) for fine-tuning commands and reproducible settings.

> **TODO (coming soon):** We will release polished fine-tuning commands and reproducible configurations in `scripts/README.md`.



# Evaluation
Evaluation commands for the EK100.
```bash
python ./run_bidirection_compo.py --fine_tune {YOUR_FINETUNED_WEIGHT} --composition --eval
```
Evaluation commands for the Others.
```bash
python ./run_bidirection_compo.py --fine_tune {YOUR_FINETUNED_WEIGHT} --eval
```



# Model Zoo
![Models](figs/Models.png)

> **Expert composition**
> - **CAST**: Spatial + Temporal (CLIP + VideoMAE)  
> - **CAVA**: Spatial + Audio (CLIP + AST)  
> - **CA<sup>2</sup>ST**: Spatial + Temporal + Audio (CLIP + VideoMAE + AST)

> **Cross-dataset evaluation**
> - We also report **zero-shot / transfer evaluation** on HD-* benchmarks using a model fine-tuned on a source dataset (e.g., **EK100 → HD-EPIC**, **EPIC-SOUNDS → HD-EPIC-SOUNDS**).
> - In the tables below, we add **Transfer (HD-*)** columns to clearly separate in-domain and cross-dataset results.



### EPIC-KITCHENS-100 (EK100)

| Method | Spatial | Temporal | Audio | Epoch | \#Frames x Clips x Crops | Fine-tune | Top-1 (EK100) | Transfer Top-1 (HD-EPIC) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| CAST | [CLIP-B/16](https://openaipublic.azureedge.net/clip/models/5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f/ViT-B-16.pt) | [VideoMAE-B/16 (pre-trained on EK100)](https://drive.google.com/file/d/1DaxOctpEkmKTi873J1jzzz_Sl-0wRai7/view?usp=sharing) | - | 50 | 16x2x3 | [log](https://drive.google.com/file/d/1yry2Nd5BEaX3kZjNYDghGHubpei-by_9/view?usp=sharing) / [checkpoint](https://drive.google.com/file/d/1pW5tMWG2N5zqQOOPcrawwQpIAhPFMoVx/view?usp=sharing) | 49.3 | 18.4 |
| CAST | ResNet-50 | [VideoMAE-B/16 (pre-trained on EK100)](https://drive.google.com/file/d/1DaxOctpEkmKTi873J1jzzz_Sl-0wRai7/view?usp=sharing) | - | 50 | 16x2x3 | log (TODO) / checkpoint (TODO) | 43.8 | - |




### Something-Something V2 (SSV2)

| Method | Spatial | Temporal | Audio | Epoch | \#Frames x Clips x Crops | Fine-tune | Top-1 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| CAST | [CLIP-B/16](https://openaipublic.azureedge.net/clip/models/5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f/ViT-B-16.pt) | [VideoMAE-B/16 (pre-trained on SSV2)](https://drive.google.com/file/d/1dt_59tBIyzdZd5Ecr22lTtzs_64MOZkT/view?usp=sharing) | - | 50 | 16x2x3 | [log](https://drive.google.com/file/d/1wOjcXSen9B9R2CIQ8ge7HrRufr_MmMcN/view?usp=sharing) / [checkpoint](https://drive.google.com/file/d/1RrAVF4tlpZCPYNY49M0pKQfopP6p6Vir/view?usp=sharing) | 71.6 |

### Kinetics-400 (K400)

| Method | Spatial | Temporal | Audio | Epoch | \#Frames x Clips x Crops | Fine-tune | Top-1 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| CAST | [CLIP-B/16](https://openaipublic.azureedge.net/clip/models/5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f/ViT-B-16.pt) | [VideoMAE-B/16 (pre-trained on K400)](https://drive.google.com/file/d/1MzwteHH-1yuMnFb8vRBQDvngV1Zl-d3z/view?usp=sharing) | - | 70 | 16x5x3 | [log](https://drive.google.com/file/d/1Npw-GblhSGWVx0nU06ztjDLMFcazeCx6/view?usp=sharing) / [checkpoint](https://drive.google.com/file/d/16ndsBVNjRuJMRM40P0-a3Q1JVA8tNLK7/view?usp=sharing) | 85.3 |


---

### EPIC-SOUNDS (Audio-Visual)

| Method | Spatial | Temporal | Audio | Params | Fine-tune | Top-1 (EPIC-SOUNDS) | Transfer Top-1 (HD-EPIC-SOUNDS) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| CAST | [CLIP-B/16](https://openaipublic.azureedge.net/clip/models/5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f/ViT-B-16.pt) | [VideoMAE-B/16 (pre-trained on EK100)](https://drive.google.com/file/d/1DaxOctpEkmKTi873J1jzzz_Sl-0wRai7/view?usp=sharing) | - | 45M | log (TODO) / checkpoint (TODO) | 47.8 | 27.8 |
| CAVA | [CLIP-B/16](https://openaipublic.azureedge.net/clip/models/5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f/ViT-B-16.pt) | - | [AST](https://www.dropbox.com/s/ca0b1v2nlxzyeb4/audioset_10_10_0.4593.pth?dl=1) | 44M | log (TODO) / checkpoint (TODO) | 60.3 | 28.6 |
| CA<sup>2</sup>ST | [CLIP-B/16](https://openaipublic.azureedge.net/clip/models/5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f/ViT-B-16.pt) | [VideoMAE-B/16 (pre-trained on EK100)](https://drive.google.com/file/d/1DaxOctpEkmKTi873J1jzzz_Sl-0wRai7/view?usp=sharing) | [AST](https://www.dropbox.com/s/ca0b1v2nlxzyeb4/audioset_10_10_0.4593.pth?dl=1) | 62M | log (TODO) / checkpoint (TODO) | 61.0 | 28.1 |


### VGG-Sound (Audio-Visual)

| Method | Spatial | Temporal | Audio | Params | Fine-tune | Top-1 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| CAST | [CLIP-B/16](https://openaipublic.azureedge.net/clip/models/5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f/ViT-B-16.pt) | [VideoMAE-B/16 (pre-trained on K400)](https://drive.google.com/file/d/1MzwteHH-1yuMnFb8vRBQDvngV1Zl-d3z/view?usp=sharing) | - | 45M | log (TODO) / checkpoint (TODO) | 54.7 |
| CAVA | [CLIP-B/16](https://openaipublic.azureedge.net/clip/models/5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f/ViT-B-16.pt) | - | [AST](https://www.dropbox.com/s/ca0b1v2nlxzyeb4/audioset_10_10_0.4593.pth?dl=1) | 44M | log (TODO) / checkpoint (TODO) | 68.2 |
| CA<sup>2</sup>ST | [CLIP-B/16](https://openaipublic.azureedge.net/clip/models/5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f/ViT-B-16.pt) | [VideoMAE-B/16 (pre-trained on K400)](https://drive.google.com/file/d/1MzwteHH-1yuMnFb8vRBQDvngV1Zl-d3z/view?usp=sharing) | [AST](https://www.dropbox.com/s/ca0b1v2nlxzyeb4/audioset_10_10_0.4593.pth?dl=1) | 62M | log (TODO) / checkpoint (TODO) | 68.3 |

### KineticsSound (Audio-Visual)

| Method | Spatial | Temporal | Audio | Params | Fine-tune | Top-1 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| CAST | [CLIP-B/16](https://openaipublic.azureedge.net/clip/models/5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f/ViT-B-16.pt) | [VideoMAE-B/16 (pre-trained on K400)](https://drive.google.com/file/d/1MzwteHH-1yuMnFb8vRBQDvngV1Zl-d3z/view?usp=sharing) | - | 45M | log (TODO) / checkpoint (TODO) | 91.6 |
| CAVA | [CLIP-B/16](https://openaipublic.azureedge.net/clip/models/5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f/ViT-B-16.pt) | - | [AST](https://www.dropbox.com/s/ca0b1v2nlxzyeb4/audioset_10_10_0.4593.pth?dl=1) | 44M | log (TODO) / checkpoint (TODO) | 92.9 |
| CA<sup>2</sup>ST | [CLIP-B/16](https://openaipublic.azureedge.net/clip/models/5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f/ViT-B-16.pt) | [VideoMAE-B/16 (pre-trained on K400)](https://drive.google.com/file/d/1MzwteHH-1yuMnFb8vRBQDvngV1Zl-d3z/view?usp=sharing) | [AST](https://www.dropbox.com/s/ca0b1v2nlxzyeb4/audioset_10_10_0.4593.pth?dl=1) | 62M | log (TODO) / checkpoint (TODO) | 93.3 |

### UCF-101 (Audio-Visual)

| Method | Spatial | Temporal | Audio | Params | Fine-tune | Top-1 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| CAST | [CLIP-B/16](https://openaipublic.azureedge.net/clip/models/5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f/ViT-B-16.pt) | [VideoMAE-B/16 (pre-trained on K400)](https://drive.google.com/file/d/1MzwteHH-1yuMnFb8vRBQDvngV1Zl-d3z/view?usp=sharing) | - | 45M | log (TODO) / checkpoint (TODO) | 96.9 |
| CAVA | [CLIP-B/16](https://openaipublic.azureedge.net/clip/models/5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f/ViT-B-16.pt) | - | [AST](https://www.dropbox.com/s/ca0b1v2nlxzyeb4/audioset_10_10_0.4593.pth?dl=1) | 44M | log (TODO) / checkpoint (TODO) | 96.1 |
| CA<sup>2</sup>ST | [CLIP-B/16](https://openaipublic.azureedge.net/clip/models/5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f/ViT-B-16.pt) | [VideoMAE-B/16 (pre-trained on K400)](https://drive.google.com/file/d/1MzwteHH-1yuMnFb8vRBQDvngV1Zl-d3z/view?usp=sharing) | [AST](https://www.dropbox.com/s/ca0b1v2nlxzyeb4/audioset_10_10_0.4593.pth?dl=1) | 62M | log (TODO) / checkpoint (TODO) | 97.2 |


> **TODO:** Release checkpoints/logs for (i) audio-visual datasets.




## Acknowledgements

This project is built upon [VideoMAE](https://github.com/MCG-NJU/VideoMAE), [MAE](https://github.com/pengzhiliang/MAE-pytorch), [CLIP](https://github.com/openai/CLIP), and [BEiT](https://github.com/microsoft/unilm/tree/master/beit). Thanks to the contributors of these great codebases.



## License

This project is under the **CC BY-NC 4.0** license. See [LICENSE](LICENSE) for details.



# Citation

```bibtex
@article{lee2025ca2st,
  title={CA^2ST: Cross-Attention in Audio, Space, and Time for Holistic Video Recognition},
  author={Lee, Jongseo and Chang, Joohyun and Lee, Dongho and Choi, Jinwoo},
  journal={TPAMI},
  year={2025},
}
```
