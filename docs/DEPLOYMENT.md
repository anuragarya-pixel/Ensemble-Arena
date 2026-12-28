# Publish Ensemble Arena on GitHub and Streamlit

[Project overview](../README.md) · [CSV checks](../examples/README.md)

## 1. Prepare the project

Extract the ZIP. Open the inner folder that contains `app.py` and `requirements.txt`. On Windows, click the File Explorer address bar, type `powershell` and press Enter. Check the folder with `Get-ChildItem -Force`. With Python 3.12 installed, you can test the project using `run_windows.bat`. Stop the server with Ctrl+C.

Keep the source files together. Include the hidden folders for the theme and test workflow. Leave out virtual environments, personal datasets, trained models and secrets. The example data in this release is synthetic.

## 2. Choose one GitHub route

### New or empty repository

Create [a new repository](https://github.com/new) called `ensemble-arena` on your GitHub profile. Leave the initial README, license and gitignore choices unchecked. This project supplies a README and ignore rules. If you already have an empty repository, use its HTTPS URL in the commands below.

Install [Git for Windows](https://git-scm.com/download/win) if needed. Open PowerShell in the extracted project folder. Substitute your GitHub username and repository name.

```powershell
git init -b main
git add .
git status
git commit -m "Add Ensemble Arena with 12 interactive ML experiments"
git remote add origin https://github.com/YOUR_USERNAME/ensemble-arena.git
git push -u origin main
```

Review the files at the status step. If Git asks for author identity, set `git config user.name "Your Name"` and `git config user.email "YOUR_GITHUB_EMAIL"` in this folder and retry the commit. Complete the GitHub sign-in prompt when pushing.

### Repository with existing commits

Start in a separate parent folder. Replace the example URL with the existing repository URL.

```powershell
git clone https://github.com/YOUR_USERNAME/ensemble-arena.git
cd ensemble-arena
git switch -c update-ensemble-arena
```

Copy the contents of the extracted project into the cloned folder, including the dotfiles. Preserve the clone's .git directory. Merge any local edits that you want to keep. Review the changes and run the following commands.

```powershell
git add .
git status
git diff --cached --stat
git commit -m "Update Ensemble Arena and preserve CSV labels"
git push -u origin update-ensemble-arena
```

On GitHub, open a pull request into the default branch. Review the checks and merge it. Use that branch in Streamlit. If the repository already deploys automatically, check the existing app after the merge.

### Browser alternative

Open the repository and choose **Add file → Upload files** or the empty repository's upload link. Drag the contents of the extracted folder into the page and commit the changes. Verify the hidden folders were included. Git from PowerShell is preferable if the browser skips them. Verify that `app.py`, `playground.py`, `playground_app.py`, the other Python modules, `style.css`, `requirements.txt` and `packages.txt` appear at the top level.

## 3. Deploy to Streamlit Community Cloud

1. Sign in at [share.streamlit.io](https://share.streamlit.io/) and connect the GitHub account that has admin permission on the repository. Grant repository access if prompted.
2. Select **Create app** and **Yup, I have an app**.
3. Choose your repository, the branch with the updated code (usually `main`) and the entrypoint `app.py`. If you put the project in a subfolder, include that folder in the path.
4. Optionally choose an available subdomain. In **Advanced settings**, select Python **3.12**. Leave secrets blank. This app needs no API key or database.
5. Click **Deploy**. The first installation includes several ML packages. After it finishes, check the app's visibility before sharing the URL.
6. Open **Stacking classifier** and verify that the diagram renders. Then run the [CSV checks](../examples/README.md). For a full Python deployment, XGBoost should be available in stacking.

## Troubleshooting

- Missing repository in the selector — check GitHub authorization and admin access.
- Missing module or stylesheet — check the branch, entrypoint, complete upload and filename capitalization.
- Installation errors — review the first error in the deployment logs. Confirm Python 3.12, requirements.txt and packages.txt are present. The latter installs the Linux OpenMP runtime.
- A Git push is rejected because the remote contains work — use the existing repository route and preserve its history.

[GitHub import instructions](https://docs.github.com/en/migrations/importing-source-code/using-the-command-line-to-import-source-code/adding-locally-hosted-code-to-github) · [Streamlit deployment instructions](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)
