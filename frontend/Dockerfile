# Built from the repository root (docker-compose: context .), so the
# benchmark report produced by the audio-engine is served with the UI.
FROM nginx:alpine

COPY frontend/nginx.conf /etc/nginx/conf.d/default.conf
COPY frontend/index.html frontend/style.css frontend/app.js /usr/share/nginx/html/
COPY audio-engine/benchmark/results/ /usr/share/nginx/html/benchmark/

EXPOSE 80
