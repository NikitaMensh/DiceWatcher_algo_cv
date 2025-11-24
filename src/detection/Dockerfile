FROM demisto/opencv:1.0.0.5736532

WORKDIR /api

COPY ./src/detection/requirements.txt /api/requirements.txt

RUN --mount=type=cache,target=/root/.cache/pip pip install -r requirements.txt

COPY ./src/detection /api

EXPOSE 8008

CMD ["uvicorn", "detection:app", "--host", "0.0.0.0", "--port", "8000"]
