
from kivy.app import App
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.image import Image as KivyImage
from kivy.uix.button import Button
from kivy.graphics.texture import Texture
import cv2
from gtts import gTTS
import os
from PIL import Image as PILImage
import torch
from torchvision import transforms

class MainApp(App):
    def build(self):
        self.capture = cv2.VideoCapture(0)
        layout = BoxLayout(orientation='vertical')
        self.image = KivyImage()
        btn = Button(text="फोटो लेकर पहचानिए")
        btn.bind(on_press=self.recognize_image)
        layout.add_widget(self.image)
        layout.add_widget(btn)

        self.model = torch.hub.load('pytorch/vision', 'resnet18', pretrained=True)
        self.model.eval()
        LABELS_URL = "https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt"
        import urllib.request
        with urllib.request.urlopen(LABELS_URL) as f:
            self.categories = [line.strip().decode('utf-8') for line in f.readlines()]

        # Welcome message
        tts = gTTS(text="आपका स्वागत है, यह है Lintas View ऐप", lang='hi')
        tts.save("welcome.mp3")
        os.system("mpg123 welcome.mp3")

        return layout

    def recognize_image(self, *args):
        ret, frame = self.capture.read()
        if ret:
            buf = cv2.flip(frame, 0).tobytes()
            img_texture = Texture.create(size=(frame.shape[1], frame.shape[0]), colorfmt='bgr')
            img_texture.blit_buffer(buf, colorfmt='bgr', bufferfmt='ubyte')
            self.image.texture = img_texture

            img = PILImage.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            preprocess = transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
            ])
            input_tensor = preprocess(img).unsqueeze(0)
            with torch.no_grad():
                output = self.model(input_tensor)
                _, index = output[0].max(0)
            prediction = self.categories[index]
            sentence = f"यह एक {prediction} है"
            tts = gTTS(text=sentence, lang='hi')
            tts.save("output.mp3")
            os.system("mpg123 output.mp3")

if __name__ == '__main__':
    MainApp().run()
