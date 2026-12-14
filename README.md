# cmput644-logo-resiliency-quantification
This instruction is for Windows machines, I do not have access to another machine to test on, so this instruction may not work on other machines. Please contact me if there is any trouble running on Windows.
First, go to the terminal clone the directory, and open Docker Deskstop.
```bash
git clone https://github.com/Lameuta/cmput644-logo-resiliency-quantification.git
cd cmput644-logo-resiliency-quantification
docker build -t cmput644 .
docker run -it --gpus all -v "[path]:/app" -v /app/.pixi cmput644 bash
```
Example:
```bash
docker run -it --gpus all -v "C:\Users\giaso\cmput644-logo-resiliency-quantification:/app" -v /app/.pixi cmput644 bash
```

Make sure we have access to GPU:
```bash
pixi run pip install --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu124 
```
Download the models:

```bash
mkdir -p models
pixi run gdown   --id "15pfVWnZR-at46gqxd50cWhrXemP8oaxp"   -O models/ocr_pretrained.pth.tar
pixi run gdown   --id "1BxJf5lAcNEnnC0In55flWZ89xwlYkzPk"   -O models/ocr_siamese.pth.tar
pixi run gdown   --id "1fr5ZxBKyDiNZ_1B6rRAfZbAHBBoUjZ7I"   -O models/expand_targetlist.zip
unzip -o models/expand_targetlist.zip -d models
```

Also download the files in the link: https://drive.google.com/drive/folders/1VaiIpVAvys7_b6vZXrcVykDU6Q814Xkm?usp=sharing

Start by getting the estimations and empirical adversarial perturbation with PGD, for OCR-Siamese:
```bash
pixi run python estimate.py --n 1 --out sample_csv.csv
```
Getting the estimations and empirical adversarial perturbation with PGD, but for ViT:
```bash
pixi run python more_models.py --n 1 --out_csv min_eps_vitv2.csv --models vit
```
Please note that PGD is an optimization attack, so it not might return the exact same results. For convenience, we provided the results.

Spearman tests on what we just had, (for convenience, you can use the results from the files mentioned below):
```bash
pixi run python analyse.py min_eps_vit.csv
pixi run python analyse.py min_eps_results_v5.csv
```

Run to obtain branch decomposition results, (for convenience, you can use the results from the files mentioned below):
```bash
pixi run python branch_decomposition.py --in_csv min_eps_results_v5.csv
```

Run to obtain frequency results, (for convenience, you can use the results from the files mentioned below):
```bash
pixi run python freq_analyse.py --out sample_freq_results.csv
```

Run to fine-tune the OCR-Siamese model, (for convenience, you can use the results from the files mentioned below):
```bash
pixi run python robust_finetune.py --out_csv sample_ft_dbp_e18.csv --n_eval 10 --out_model sample_ft_dbp_e18.pt --plot --plot_dir ft_plot_dbp --lam 3.0 --mode dbp --lr 2e-5 --steps 500 --eps_target 18
```

And if you want to evaluate the fine-tune model only, (for convenience, you can use the results from the files mentioned below, if you don't want to, simple change out_csv):
```bash
pixi run python robust_finetune.py --out_csv ft_dbp_e18.csv --n_eval 100 --out_model ft_dbp_e18.pt --plot --plot_dir ft_plot_dbp --lam 3.0 --mode dbp --lr 2e-5 --steps 500 --eps_target 18 --eval_only
```




