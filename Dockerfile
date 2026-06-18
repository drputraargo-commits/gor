FROM public.ecr.aws/lambda/python:3.11-gpu

# Install CUDA lib + library kamu
RUN pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

COPY app.py ${LAMBDA_TASK_ROOT}

CMD ["app.handler"]
