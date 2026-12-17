import threading

from kivy.app import App
from kivy.clock import Clock
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.button import Button
from kivy.uix.label import Label

from red import DATOS, RedXOR

EPOCAS = 10000


class IAApp(App):
    title = "IA XOR"

    def build(self):
        self.red = RedXOR(semilla=1)
        raiz = BoxLayout(orientation="vertical", padding=24, spacing=16)
        raiz.add_widget(Label(
            text="Mi primera IA\nAprende la función XOR",
            font_size="24sp", halign="center", size_hint_y=0.2))
        self.estado = Label(text="Sin entrenar", font_size="18sp", size_hint_y=0.15)
        raiz.add_widget(self.estado)
        self.resultados = Label(text="", font_size="20sp", size_hint_y=0.35)
        raiz.add_widget(self.resultados)
        self.boton = Button(text="Entrenar", font_size="22sp", size_hint_y=0.2)
        self.boton.bind(on_release=self.entrenar)
        raiz.add_widget(self.boton)
        self.mostrar()
        return raiz

    def mostrar(self):
        lineas = []
        for x, esperado in DATOS:
            _, p = self.red.predecir(x)
            lineas.append(f"{x[0]} XOR {x[1]}  ->  {p:.3f}   (esperado {esperado})")
        self.resultados.text = "\n".join(lineas)

    def entrenar(self, *_):
        self.boton.disabled = True
        self.red = RedXOR()
        threading.Thread(target=self._trabajo, daemon=True).start()

    def _trabajo(self):
        error = 1.0
        for epoca in range(1, EPOCAS + 1):
            error = self.red.entrenar_epoca()
            if epoca % 500 == 0:
                Clock.schedule_once(
                    lambda dt, e=epoca, er=error: self._progreso(e, er))
        Clock.schedule_once(lambda dt: self._fin(error))

    def _progreso(self, epoca, error):
        self.estado.text = f"Época {epoca}/{EPOCAS}  |  error {error:.4f}"

    def _fin(self, error):
        self.estado.text = f"Listo. Error final {error:.4f}"
        self.mostrar()
        self.boton.disabled = False
        self.boton.text = "Entrenar de nuevo"


if __name__ == "__main__":
    IAApp().run()
