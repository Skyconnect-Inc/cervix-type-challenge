# Cervix type challenge

## The task

Build a small system that looks at a photo of a cervix and suggests its **type**: 1, 2 or 3.
Budget about **2 hours**.

Clinics that screen for cervical cancer photograph the cervix after applying acetic acid.
Before choosing a treatment, the clinician needs to know the type:

| Type | What the clinician can see | What it usually means |
|---|---|---|
| Type 1 | The whole transformation zone is on the surface | Ablation (cryo or thermal) is often possible |
| Type 2 | Partly inside the canal, but still fully visible | Ablation may be possible |
| Type 3 | Partly or fully hidden inside the canal | Ablation is usually unsuitable, refer for excision (LEEP) |

A wrong type can send a patient to a treatment that cannot reach the lesion. Your system
**suggests** a type. A clinician always makes the call.

You build four pieces, start to end:

1. **A model**, trained in `notebooks/train.ipynb`. Any approach.
2. **MLflow** tracking your runs, holding the model in its registry, and serving it.
3. **A backend** that takes a photo, asks the MLflow model server, and returns the answer.
4. **A web page** where someone uploads a photo and reads the answer.

A simple thing that works end to end, with honest notes, beats a clever model with nothing around it.

## Pass criteria

**You pass only if all six are true.** We check them on our machine, without fixing anything.

1. `make check` prints six `PASS` lines.
2. `notebooks/train.ipynb` runs top to bottom and is saved with its outputs.
3. The champion run's `test_macro_f1` is measured on photos the model never trained on.
4. The web page shows, for an uploaded photo: the suggested type, how sure the model is in
   plain words, the model version, and its test score read live from MLflow.
5. Uploading a file that is not a photo shows a readable error on the page, not a crash.
6. `SUBMISSION.md` is filled in.

**Then we score you out of 100:**

| Points | What earns them |
|---|---|
| 25 | **Honest evaluation.** We run your model on photos you never had labels for. The closer our score is to the one you logged, the better |
| 20 | **Works end to end.** Everything starts with the commands below and behaves as described |
| 15 | **Knowing the data.** Your notes show you looked at it and say what could mislead a model |
| 15 | **Clinical judgement.** You name the mistake that would hurt a patient most, and say how often your model makes it |
| 10 | **MLflow use.** Parameters, several metrics, the confusion matrix, a registered model. Comparing more than one run earns extra |
| 10 | **Backend and page.** Clear errors, an answer a clinician reads at a glance, an obvious warning when the model is unsure |
| 5 | **Notes.** `SUBMISSION.md` is short, specific and honest about the limits |

There is no minimum accuracy. This is a hard dataset: an honest 0.45 beats a 0.85 that
falls apart on new photos.

## Run it

You need:

- macOS or Linux (on Windows, use WSL), 8 GB of memory and 5 GB of free disk. No GPU.
- `make` (on a Mac: `xcode-select --install`).
- [uv](https://docs.astral.sh/uv/) and the [GitHub CLI](https://cli.github.com/) (`gh`), logged in.
- [Docker](https://docs.docker.com/get-docker/) with Compose, or Podman.
- A Kaggle account. Under [Settings](https://www.kaggle.com/settings), choose **Create New Token**,
  save the file as `~/.kaggle/kaggle.json`, then run `chmod 600 ~/.kaggle/kaggle.json`.

Do the first three lines **before** you start the clock. Together they download about 3 GB.

```bash
make install               # Python packages for the notebook
make data                  # ~200 MB of 224x224 cervix photos into data/
docker compose build       # one image for the three servers below

docker compose up          # terminal 1 - MLflow :5050, model server :5051, your backend :8000
make notebook              # terminal 2 - train, log, register
make check                 # checks the pieces fit together
```

- MLflow is at http://127.0.0.1:5050 and your page at http://127.0.0.1:8000.
- The model server waits until a model has the `champion` alias, then serves it. After you
  move the alias, run `docker compose restart model`.
- The backend reloads when you save `backend/app.py`.
- Need another package? `uv add <name>`, then `docker compose build`, so we get it too.
- No Docker? `make mlflow`, `make serve` and `make api` in three terminals do the same.

The photos are [this Kaggle dataset](https://www.kaggle.com/datasets/ofriharel/224-224-cervical-cancer-screening),
a 224x224 copy of the [Intel and MobileODT cervical screening competition](https://www.kaggle.com/c/intel-mobileodt-cervical-cancer-screening)
photos. `make data` downloads it for you. Use them for this exercise only. `data/kaggle/train` and `data/kaggle/additional_*` have
labels (the folder name). The two test folders have none. Do not look for them.

## What is in the box

```
cervix/contract.py     names and helpers everything shares.   DO NOT CHANGE
check.py              the wiring check.                      DO NOT CHANGE
docker-compose.yml    the three servers
scripts/              starts the model server once a champion exists
notebooks/train.ipynb start here
backend/app.py        two routes to fill in
web/index.html        a bare page that already posts to /predict
SUBMISSION.md         your notes. fill this in
```

## The contract

`make check` tests these. Everything else is your call.

**MLflow.** The model is registered as `cervix-type` with the alias `champion`.
The run behind it logs a metric called `test_macro_f1` and an artifact called
`confusion_matrix.png`. Log whatever else you think a reviewer needs to trust it.

**Model server.** The `model` service (or `make serve`) runs the champion with `mlflow models serve`. It takes

```json
{"dataframe_records": [{"image": "<base64 of the image file bytes>"}]}
```

and returns one row per image with the keys `type_1`, `type_2`, `type_3`, which are
probabilities that add up to 1. `cervix/contract.py` has `encode_image` and `decode_image`.
A custom [`mlflow.pyfunc.PythonModel`](https://mlflow.org/docs/latest/python_api/mlflow.pyfunc.html)
is the usual way to get there. Put the image preprocessing inside the model.

The model server runs in Linux inside Docker and cannot see your notebook. A class defined
in the notebook itself travels with the model. A class you import from a `.py` file does
not, unless you pass that file to `log_model(..., code_paths=["your_file.py"])`.
If `make check` passes, it works.

**Backend.** `POST /predict` takes a multipart file field called `file` and returns

```json
{
  "predicted_type": "type_2",
  "probabilities": {"type_1": 0.1, "type_2": 0.7, "type_3": 0.2},
  "model": {"name": "cervix-type", "version": "3"}
}
```

You may add fields. A file that is not an image gets a 4xx with a message a person can read.
`GET /model` returns at least `{"version": ..., "metrics": {...}}` for the champion.

**Web page.** A clinician uploads a photo and understands the answer, including how sure the
model is, without reading JSON. The page also shows which model version answered and how
well it did on your test set, read live from MLflow, so a supervisor can judge how far to trust it.

## Hand in

Work in your own **private** copy of this repo:

```bash
gh repo create cervix-type-<your-name> --private --clone \
  --template Skyconnect-Inc/cervix-type-challenge
```

(Or on GitHub: **Use this template** -> **Create a new repository** -> **Private**.)

When you are done:

1. Stop the servers. Save the notebook with its outputs showing.
2. Commit and push your code, notebook and `SUBMISSION.md`.
3. Publish your model as a release. `mlflow.db` and `mlartifacts/` hold it, and they stay
   out of git:

   ```bash
   zip -r model.zip mlflow.db mlartifacts
   gh release create v1 model.zip --title "Champion model" --notes "test_macro_f1: <your number>"
   ```

4. Add **GodsonNtungi** to the repo: **Settings -> Collaborators -> Add people**, or

   ```bash
   gh api -X PUT repos/<your-user>/cervix-type-<your-name>/collaborators/GodsonNtungi -f permission=pull
   ```

Adding us is your hand-in. We look at the last commit pushed before then.

We will run your champion model on photos you have not seen. If the number we get is far
from the number you logged, we will want to know why, so tell us in `SUBMISSION.md` if
you think it will be.
