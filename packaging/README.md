# Building the Fungus App as a program

The Fungus App is built with PyInstaller into a folder you can zip and give to anyone: no Python, no installing.

| System | Result | Download name |
|---|---|---|
| Windows | `dist/FungusApp/FungusApp.exe` | `fungus-windows.zip` |
| Linux | `dist/FungusApp/FungusApp` | `fungus-linux.tar.gz` |
| macOS (Apple silicon) | `dist/FungusApp/Fungus App.app` | `fungus-mac.zip` |

(Each archive unpacks to a folder called `FungusApp`.)

PyInstaller cannot build for another system, so each one is built on its own system. Two ways:

## 1. GitHub builds all three (recommended)

Step by step (Windows, PowerShell). Skip a step you have already done.

**One time: set up Git and GitHub**

```powershell
winget install --id Git.Git -e
winget install --id GitHub.cli -e          # optional: lets you start and download builds from the command line
```

Close and reopen PowerShell, then tell Git who you are:

```powershell
git config --global user.name "Your Name"
git config --global user.email "you@example.com"
```

On github.com click **New repository**, give it a name (for example `fungus-project`), leave "Add a README" **unchecked**, create it,
and copy its address (`https://github.com/<your-user>/fungus-project.git`).

**Put the project on GitHub**

```powershell
cd C:\Users\Bright\fungus_project
git init -b main
Add-Content .gitignore "dist/"
Add-Content .gitignore "build/"
mkdir .github\workflows
copy packaging\build-fungus-app.yml .github\workflows\build-fungus-app.yml
git add .
git status
```

Read the `git status` list before going on: it should show your code, `packaging/`, `.github/` and `fungus_calibration.json`, but
**no** `funlab/`, `.pt` model files or `backup_...` folders (`.gitignore` already leaves those out). Then:

```powershell
git commit -m "Fungus App, Training Studio and packaging"
git remote add origin https://github.com/<your-user>/fungus-project.git
git push -u origin main
```

The first push opens a browser window to sign in to GitHub.

**Build all three programs**

Either on the website: your repository > **Actions** > **Build Fungus App** > **Run workflow** > green **Run workflow** button.
Or from PowerShell:

```powershell
gh auth login                               # once
gh workflow run "Build Fungus App"
gh run watch                                # shows the progress (about 15-25 minutes)
```

When the run is green, its page lists three downloads under **Artifacts**: `fungus-windows`, `fungus-linux`, `fungus-mac`.
From PowerShell:

```powershell
gh run download -n fungus-windows
gh run download -n fungus-linux
gh run download -n fungus-mac
```

**Make a release (a normal download page)**

```powershell
git tag fungus-app-v1.0
git push origin fungus-app-v1.0
```

After the build, the repository's **Releases** page has `fungus-windows.zip`, `fungus-linux.tar.gz` and `fungus-mac.zip`.

**Later changes**

```powershell
git add -A
git commit -m "What you changed"
git push
```

then run the workflow again (or push a new tag such as `fungus-app-v1.1`).

**The trained model is not in the download.** `.gitignore` keeps `*.pt` files out of Git, so the programs come without a
model. After unzipping, put your `trained_model` folder (the one holding `U-Net-PT\model.pt`) next to `FungusApp.exe` (on macOS next
to `Fungus App.app`); the app finds it when it opens. (To include a model in the build anyway: `git add -f trained_model/U-Net-PT/model.pt`.
It is 57 MB and every retrained model would add another 57 MB to the repository's history.)

**If a build fails:** open the run on the Actions page, click the red step, and copy the end of its log to me.

**Cost:** public repositories build free. For a private repository, GitHub's free plan gives a monthly allowance of build minutes,
and as far as I know a macOS minute counts ten times and a Windows minute twice; one run of all three can use several hundred
of them. Check your plan under Settings > Billing.

If GitHub retires a runner name (`windows-2022`, `ubuntu-22.04`, `macos-15`) the run fails at once with a message saying so:
change that one name in the workflow file.

## 2. On your own computer

```
pip install pyinstaller PyQt5 opencv-python-headless numpy torch
python packaging/build_fungus_app.py
```

Use **opencv-python-headless**. The normal `opencv-python` carries its own copy of Qt, and then PyQt5 programs do not start
("could not load the Qt platform plugin xcb"). `--no-check` skips the self-test.

## What is next to the program

`fungus_calibration.json` and, when the project has one, the `trained_model` folder are copied beside the program. The app
looks for `trained_model` next to itself when it opens (on macOS: next to the `.app`). To ship a different model, put a
folder `trained_model/<model name>/model.pt` there; to send the app without a model, delete that folder and let the user press
**Browse...** next to Model.

## Good to know

* **Windows** may show "Windows protected your PC" (the program is not code-signed). Click *More info > Run anyway*.
* **macOS** blocks unsigned programs: right-click the app > *Open* once, or run `xattr -dr com.apple.quarantine "Fungus App.app"`.
  Only Apple silicon is built: PyTorch no longer ships Intel-Mac versions.
* **Linux**: the computer needs the usual Qt libraries (`sudo apt install libxcb-cursor0 libxkbcommon-x11-0 libxcb-xinerama0`).
  Built on Ubuntu 22.04, so it runs on that and newer.
* The built program runs on the CPU. Measuring one image takes a few seconds; Measure All simply goes through them one by one.
* Every run writes a log file into a **`logs`** folder next to the program (`logs\fungus_app_<date>_<time>.log`; if that folder
  cannot be written, into the user's data folder: Windows `%APPDATA%\Fungus\logs`, macOS `~/Library/Application Support/Fungus/logs`,
  Linux `~/.local/share/Fungus/logs`). It lists what the program did (model loaded, each image measured, Measure All) and every error with
  its details. If the program crashes hard, quits by itself or hangs, the log says where; a job that takes more than a minute
  writes what every thread is doing into the log. The next start says at the top of its own log when the run before did not end
  normally. The newest 20 logs are kept. **Help > Open the log folder** opens the folder. Send the newest log when something goes wrong.
* The program remembers its settings (folders, overlay colour) per user, not in its own folder.
