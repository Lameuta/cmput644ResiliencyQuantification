# cmput644-logo-resiliency-quantification
This instruction is for Windows machines, I do not have access to another machine to test on, so this instruction may not work on other machines. Please contact me if there is any trouble running on Windows.
First, go to the terminal clone the directory, and open Docker Deskstop.
```bash
git clone
cd
docker run -it --gpus all -v "/c/Users/giaso/PhishIntention:/app" phishintention bash
```
Install the set up for pixi:
```bash
pixi install ./scripts/setup.bat 
```
Download the models:

```bash
mkdir -p models
pixi run gdown   --id "15pfVWnZR-at46gqxd50cWhrXemP8oaxp"   -O models/ocr_pretrained.pth.tar
pixi run gdown   --id "1BxJf5lAcNEnnC0In55flWZ89xwlYkzPk"   -O models/ocr_siamese.pth.tar
pixi run gdown   --id "1fr5ZxBKyDiNZ_1B6rRAfZbAHBBoUjZ7I"   -O models/expand_targetlist.zip
unzip -o models/expand_targetlist.zip -d models
```

Start by getting the estimations and empirical adversarial perturbation with PGD, for OCR-Siamese:
```bash
pixi run python estimate.py --n 3 --out sample_csv.csv
```
Getting the estimations and empirical adversarial perturbation with PGD, but for ViT:
```bash
pixi run python more_models.py --n 3 --out sample_csv_vit.csv
```
Please note that PGD is an optimization attack, so it not might return the exact same results.

Spearman tests on what we just had, (for convenience, you can use the results from the files mentioned below):
```bash
pixi run python analyse.py min_eps_vit.csv
pixi run python analyse.py min_eps_resultsv5.csv
```

Run to obtain branch decomposition results:
```bash
pixi run python branch_decomposition.py --in min_eps_results_v5.csv
```

Run to obtain frequency results:
```bash
pixi run python freq_analyse.py --out sample freq_results.csv
```

Run to fine-tune the OCR-Siamese model:
```bash
pixi run python robust_finetune.py --out_csv ft_dbp_e18.csv --n_eval 10 --out_model ft_dbp_e18.pt --plot --plot_dir ft_plot_dbp --lam 3.0 --mode dbp --lr 2e-5 --steps 500 --eps_target 18
```

And if you want to evaluate the fine-tune model only:
```bash
pixi run python robust_finetune.py --out_csv ft_dbp_e18.csv --n_eval 100 --out_model ft_dbp_e18.pt --plot --plot_dir ft_plot_dbp --lam 3.0 --mode dbp --lr 2e-5 --steps 500 --eps_target 18 --eval_only
```




