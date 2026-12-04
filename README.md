# DigitApi

Django API for digit, alphabet, and OCR prediction.

## Run locally

```bash
git clone git@github.com:bash02/DigitApi.git
cd DigitApi

pipenv install
pipenv shell
python manage.py migrate
python manage.py runserver
```

The API is available at `http://127.0.0.1:8000/`.

## Run with Docker

Docker automatically runs database migrations before starting Django.

```bash
docker compose up --build
```

To run in the background:

```bash
docker compose up --build -d
```

Stop the containers:

```bash
docker compose down
```

The API is available at `http://localhost:8000/`. Uploaded media is stored in the `digit-media` Docker volume.

## Train the models

Training is not run automatically when Django or the API views start.

Run all models:

```bash
docker compose run --rm web python manage.py train_models --model all
```

Or train a specific model:

```bash
docker compose run --rm web python manage.py train_models --model digit
docker compose run --rm web python manage.py train_models --model alphabet
```

Training options:

```bash
docker compose run --rm web python manage.py train_models --model digit --epochs 10 --batch-size 64
docker compose run --rm web python manage.py train_models --model digit --digit-data ./mnist_extracted
docker compose run --rm web python manage.py train_models --model alphabet --alphabet-data ./alphabet
```

You can also run the command locally inside the Pipenv shell:

```bash
python manage.py train_models --model all
```
