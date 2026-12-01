import os
from PIL import Image, ImageOps

def resize_with_padding(image_path, output_path, target_size=(224, 224)):
    # 1. Abrir la imagen
    img = Image.open(image_path)
    
    # 2. Cambiar el tamaño manteniendo la relación de aspecto
    # thumbnail modifica la imagen en su lugar sin pasar el límite de target_size
    img.thumbnail(target_size, Image.Resampling.LANCZOS)
    
    # 3. Crear el fondo negro del tamaño objetivo (224x224)
    new_img = Image.new("RGB", target_size, (0, 0, 0))
    
    # 4. Pegar la imagen redimensionada en el centro del fondo negro
    # Esto calcula automáticamente el padding a los lados o arriba/abajo
    x_offset = (target_size[0] - img.size[0]) // 2
    y_offset = (target_size[1] - img.size[1]) // 2
    new_img.paste(img, (x_offset, y_offset))
    
    # 5. Guardar el resultado
    new_img.save(output_path)

# Ejemplo de uso para una sola imagen:
# resize_with_padding("imagen_original.jpg", "imagen_224x224.jpg")
input_folder = "./DDBB local/imagenes"
output_folder = "./DDBB local/imagenes_224"

# Crear la carpeta de salida si no existe
os.makedirs(output_folder, exist_ok=True)

# Extensiones de imagen permitidas
valid_extensions = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

for filename in os.listdir(input_folder):
    if filename.lower().endswith(valid_extensions):
        input_path = os.path.join(input_folder, filename)
        output_path = os.path.join(output_folder, filename)
        
        try:
            resize_with_padding(input_path, output_path)
            print(print(f"Procesada con éxito: {filename}"))
        except Exception as e:
            print(f"Error al procesar {filename}: {e}")
