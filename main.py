import cv2
from ultralytics import YOLO

# Carrega o modelo treinado
model = YOLO('runs/detect/train/weights/best.pt')

# Inicia a webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Faz a predição
    results = model(frame)
    result = results[0]  # YOLO retorna uma lista, geralmente com 1 elemento

    labels = []

    # Verifica se há caixas detectadas
    if result.boxes is not None and result.boxes.cls.numel() > 0:
        for cls_id in result.boxes.cls:
            class_id = int(cls_id.item())
            label = model.names[class_id] if class_id < len(model.names) else str(class_id)
            labels.append(label)

    # Define o texto com base nas detecções
    if 'glasses' in labels:
        texto = "COM OCULOS"
        cor = (0, 255, 0)  # verde
    else:
        texto = "SEM OCULOS"
        cor = (0, 0, 255)  # vermelho

    # Desenha o texto
    cv2.putText(frame, texto, (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, cor, 3)

    # Sobrepõe as detecções do YOLO na imagem
    annotated_frame = result.plot()
    combined_frame = cv2.addWeighted(annotated_frame, 0.6, frame, 0.4, 0)

    # Mostra o resultado
    cv2.imshow("Detecção de Óculos", combined_frame)

    # Pressione 'q' para sair
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
