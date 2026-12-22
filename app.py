import streamlit as st
import numpy as np
import cv2
from PIL import Image
from tensorflow.keras.models import load_model

model = load_model('traffic_sign_model.keras')

class_names = [
    'Hız sınırı 20 km/sa',
    'Hız sınırı 30 km/sa',
    'Hız sınırı 50 km/sa',
    'Hız sınırı 60 km/sa',
    'Hız sınırı 70 km/sa',
    'Hız sınırı 80 km/sa',
    '80 km/sa hız sınırı sonu',
    'Hız sınırı 100 km/sa',
    'Hız sınırı 120 km/sa',
    'Sollamak yasaktır',
    '3,5 ton üzeri araçlar için sollama yasağı',
    'Tali yol kavşağı',
    'Ana yol',
    'Yol ver',
    'DUR',
    'Taşıt trafiğine kapalı',
    '3,5 ton üzeri araç giremez',
    'Giriş yasaktır',
    'Genel tehlike',
    'Sola tehlikeli viraj',
    'Sağa tehlikeli viraj',
    'Çift viraj',
    'Engebeli yol',
    'Kaygan yol',
    'Sağdan daralan yol',
    'Yol çalışması',
    'Trafik ışıkları',
    'Yaya geçidi uyarısı',
    'Çocuklar',
    'Bisiklet geçebilir',
    'Buzlanma tehlikesi',
    'Vahşi hayvan geçebilir',
    'Tüm hız ve sollama yasaklarının sonu',
    'Sağa dönünüz',
    'Sola dönünüz',
    'İleri gidiniz',
    'İleri veya sağa',
    'İleri veya sola',
    'Sağdan geçiniz',
    'Soldan geçiniz',
    'Dönel kavşak',
    'Sollama yasağı sonu',
    'Ağır taşıtlar için sollama yasağı sonu'
]

st.title('🚦 Alman Trafik İşaretleri Tanıma')
st.write('Trafik tabelası görselinizi yükleyiniz.')

file = st.file_uploader('Resim yükle',type=['jpg','jpeg','png'])
if file is None:
    st.write('Örnek Tahmin Sonuçları')
    st.image('Streamlit_Testleri.png')
    
if file is not None:
    img = Image.open(file).convert('RGB')
    st.image(img,width=300)

    img = cv2.resize(np.array(img),(32,32))
    img = img.astype('float32') / 255.0
    img = np.expand_dims(img,axis=0)

    prediction = model.predict(img)
    predicted_class = np.argmax(prediction)

    st.success(f'Tahmin: {class_names[predicted_class]}')
    st.write(f'Tahmin olasılığı: %{np.max(prediction)*100:.2f}')

st.caption('Eğitim amaçlıdır. Gerçek sürüş kararlarında kullanılmamalıdır.')
st.caption('Fatma Kuşçu Koç | Capstone Project')
