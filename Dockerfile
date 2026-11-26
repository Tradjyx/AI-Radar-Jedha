FROM apache/airflow:2.10.5

COPY requirements.txt /dependencies/requirements.txt
RUN pip install -r /dependencies/requirements.txt --no-cache-dir 

# --no-cache-dir : pip ne garde pas les fichiers téléchargés,
# l'image est plus légère