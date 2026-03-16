import cv2

cap = cv2.VideoCapture("/dev/video2")  # ajuste o índice da sua webcam

# força 1080p
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

ret, frame = cap.read()
cap.release()

if not ret:
    raise RuntimeError("Falha ao capturar imagem.")

h, w, _ = frame.shape

# torna a imagem quadrada pegando o menor lado
lado = min(w, h)
x1 = (w - lado) // 2
y1 = (h - lado) // 2
quadrado = frame[y1 : y1 + lado, x1 : x1 + lado]

# zoom digital 2x = pegar a região central 50% × 50%
crop = int(lado * 0.5)
x2 = (lado - crop) // 2
y2 = (lado - crop) // 2
zoomed = quadrado[y2 : y2 + crop, x2 : x2 + crop]

# redimensiona o quadrado para o tamanho original
zoomed = cv2.resize(zoomed, (lado, lado), interpolation=cv2.INTER_LINEAR)

cv2.imwrite("foto_zoom2x.png", zoomed)
