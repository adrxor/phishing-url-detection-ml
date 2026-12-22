# Publish This Repository on GitHub

1. Create an empty repository on GitHub named `phishing-url-detection-ml`.
2. Extract this project archive and open a terminal in the extracted project directory.
3. Replace the `Your Name` placeholder in `pyproject.toml` and `CITATION.cff` with your preferred author name.
4. Initialize Git and push the project:

```bash
git init
git add .
git commit -m "Add phishing URL detection ML project"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/phishing-url-detection-ml.git
git push -u origin main
```

Replace `YOUR_USERNAME` with your GitHub username. Do not add the raw CSV dataset or trained model binaries unless you have a specific reason to distribute them. The repository downloads the dataset from UCI and records the dataset citation and checksum for reproducibility.

Before pushing, review the staged files:

```bash
git status --short
git check-ignore data/raw/PhiUSIIL_Phishing_URL_Dataset.csv
```

The second command should show that the raw CSV is ignored by `.gitignore`.
