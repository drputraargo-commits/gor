import torch

def handler(event, context):
    # Cek GPU kebaca gak
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Contoh inference
    x = torch.randn(1, 3, 224, 224).to(device)
    model = torch.hub.load('pytorch/vision:v0.10.0', 'resnet18', pretrained=True).to(device)
    model.eval()
    
    with torch.no_grad():
        output = model(x)
    
    return {
        "statusCode": 200,
        "device": device,
        "output_shape": str(output.shape)
    }
