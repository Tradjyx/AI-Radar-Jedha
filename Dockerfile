FROM apache/airflow:2.10.5

# torch en version CPU, installé AVANT le reste : sinon sentence-transformers tire la
# version CUDA (bibliothèques nvidia + triton, environ 5 Go) alors que le conteneur n'a
# pas de GPU. pip voit ensuite que torch est déjà là et ne le remplace pas.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu --no-cache-dir

COPY requirements.txt /dependencies/requirements.txt
RUN pip install -r /dependencies/requirements.txt --no-cache-dir

# --no-cache-dir : pip ne garde pas les fichiers téléchargés,
# l'image est plus légère
