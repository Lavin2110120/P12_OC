# Image de l'API. À construire depuis la racine du projet :
#   docker build -f api/Dockerfile -t api-cultures .
#   docker run -p 8000:8000 api-cultures
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /service

# Les dépendances d'abord : cette étape, la plus longue, est réutilisée tant que requirements.txt ne change pas
COPY api/requirements.txt api/requirements.txt
RUN pip install --no-cache-dir -r api/requirements.txt

# Puis le code et le modèle, les deux seules choses dont l'API a besoin
COPY api/ api/
COPY modele/ modele/

# L'API tourne sans droits d'administrateur
RUN useradd --no-create-home service
USER service

# Certains hébergeurs, comme Render, imposent le port avec la variable PORT
ENV PORT=8000
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
    CMD ["python", "-c", "import os, urllib.request as u; u.urlopen('http://localhost:' + os.environ['PORT'] + '/health')"]
CMD ["sh", "-c", "exec uvicorn api.main:app --host 0.0.0.0 --port $PORT"]
