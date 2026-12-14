EPS_MAX= 16/255        # Roh et al. 4.2 budget; upper end of the bisection range
ITERS = 150               # Roh et al. 4.2
THRESHOLD = 0.87          # Roh et al. / configs.yaml MATCH_THRE
MAX_LINEAR_REFS = 10      # cap on above-threshold refs used for eps_linear_multi
LOGO_FEATS_PATH = "LOGO_FEATS.npy"
FILENAMES_PATH = "reference_image_paths.txt"
OCR_INPUT_SIZE = (32, 100)