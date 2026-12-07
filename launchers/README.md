# Qwen4 console launchers

| Mode | What opens |
| --- | --- |
| **Qwen4 Chat Only** | Text chat with quick replies |
| **Qwen4 Chat with Images** | Chat with `/image PATH QUESTION` |
| **Qwen4 Coding Agent with Images** | A folder picker followed by chat with coding tools, `open_image`, and desktop folder approvals when Zenity is available |
| **Qwen4 Desktop Chat** | A standalone Tkinter chat window with image attachments |

On Linux, open the corresponding desktop shortcut or run the executable `.sh`
file in a terminal. On Windows, double-click the corresponding `.bat` file.
The coding-agent batch file starts the Linux launcher through WSL, which needs
CUDA, Warp-NN, and the [coding-agent sandbox dependencies](../docs/coding-agent.md).

The launchers look for the official FP8 checkpoint at
`~/Models/warp-nn/Qwen/Qwen4-35B-A3B-FP8`. Set `WARP_NN_QWEN4_MODEL` to use a
different checkpoint directory, or `WARP_NN_QWEN4_PYTHON` to select another
Python installation. The WSL launcher uses the Linux environment and model
path. Set those options inside WSL when needed.

Desktop Chat uses Python's Tkinter module. To preview the interface without
loading a model, run `python examples/qwen_gui.py --demo`. To connect it to a model
already serving Chat Completions, run `python examples/qwen_gui.py --url http://127.0.0.1:8000/v1`.

The coding agent uses an isolated copy of the selected workspace. Set
`WARP_NN_QWEN4_WORKSPACE` to pick a workspace automatically or
`WARP_NN_QWEN4_SESSION` to reopen an existing workspace session.
