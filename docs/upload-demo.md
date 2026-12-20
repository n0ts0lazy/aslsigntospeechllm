# Upload demo

A local web page over the same `InferenceEngine` the CLI uses. It runs in **mock
mode** only: results marked `[MOCK]` are placeholders, not translations.

## Run it locally

Add Gradio to the environment from the [mock harness guide](inference-mock.md):

```powershell
uv pip install --python .venv-inference/Scripts/python.exe -r requirements-inference.txt gradio==6.34.0
.\.venv-inference\Scripts\python.exe -m app
```

Open the address it prints, usually http://127.0.0.1:7860. Only this computer can
reach it. Press Ctrl+C in the terminal to stop.

Make a clip to try with `python -m inference.fixture sample.mp4`.

## Use the page

- Choose one or more videos and select **Run**. The status line shows how many are
  queued, running and finished, and how long the shared queue is.
- **Cancel** stops the current run.
- Turn on **Conversation** to use earlier videos as context. It is off by default.
- **Reset** cancels any run, forgets the conversation and clears the page.

## Limits

| Option | Local default | Space |
| --- | --- | --- |
| `--max-upload-mb` | 200 | 50 |
| `--max-duration` (seconds per video) | 60 | 30 |
| `--max-frames` (per video) | 3,600 | 1,800 |
| `--max-clips` (per run) | 8 | 4 |
| `--queue-capacity` (all visitors) | 32 | 32 |

`--port` picks the port. The server refuses uploads over the size limit while they
are arriving.

## What happens to videos and text

- Each upload moves to its own temporary folder. It is deleted after the run
  succeeds, fails or is cancelled, and when the visitor resets, removes the file or
  closes the tab.
- Files sent to the server without using the page are deleted after an hour.
- Stopping the demo with Ctrl+C deletes everything left. If the process is killed
  instead, delete the `s2s-demo-*` folder in the system temporary directory.
- Conversations stay in memory. They end on reset, when the tab closes, or after 30
  idle minutes.
- File names, video content and results are not logged. Gradio's analytics, public
  share links and browser run history are turned off.

## Tests

```powershell
.\.venv-inference\Scripts\python.exe -B -m unittest tests.test_demo -v
```

They run the CLI and the page on the same files and compare the results.

## Hugging Face Space

Do not publish a Space before the maintainer's release review. These steps only
prepare the folder:

```powershell
$space = "$env:TEMP\s2s-space"
New-Item -ItemType Directory $space | Out-Null
Copy-Item -Recurse app, inference $space
Copy-Item app\README.md $space\README.md
Copy-Item requirements-inference.txt $space\requirements.txt
```

`app/README.md` holds the Space settings. `sdk_version` there must match the Gradio
version above, and a test checks it against the installed version. The Space runs
`app/space.py`, which sets the tighter limits.

## Known limits

- The Space configuration has been run on Windows only, not on Hugging Face.
- Conversations live in one process, so the Space must run a single replica.
- There is no sign-in and no per-visitor rate limit. One visitor can fill the queue.
- The page has not been tested with a screen reader.
