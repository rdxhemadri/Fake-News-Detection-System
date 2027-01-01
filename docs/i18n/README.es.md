# Fake News Detection System — Guía rápida en español

Esta página es una introducción rápida en español. Para conocer todas las funciones, la configuración y las limitaciones, consulta el [README en inglés](../../README.md).

El proyecto verifica enlaces de noticias o texto pegado en varias capas: primero detecta sátira y clickbait, después extrae afirmaciones, busca evidencia en medios de confianza y verificadores, analiza la redacción con modelos locales y guarda un registro de auditoría verificable. Las señales de texto generado por IA y de clickbait se muestran por separado y nunca cambian el veredicto `Real`/`Fake`. Por defecto, todo funciona de forma local o sin clave; los servicios de pago son opcionales y usan tu propia clave.

## Resultados medidos y advertencia

En la prueba de referencia de 50 elementos (20 de diciembre de 2026), el resultado fue **36/50**: 16/20 noticias reales, 11/20 bulos virales y 9/10 piezas de sátira no marcadas como `Fake`. RoBERTa se mostró seguro al 100 % y se equivocó en cinco bulos. Es un análisis de fallos sobre 50 elementos, no una afirmación de precisión general; consulta la [tabla y las limitaciones completas](../../README.md#benchmark-and-evaluation).

**Un veredicto es una pista, no la verdad.** La aplicación muestra el método, la confianza, la evidencia y el recorrido de etapas para que una persona pueda revisarla. La confianza es una puntuación del modelo o de una fórmula, no una probabilidad calibrada de verdad. Nada de esto sustituye a un verificador profesional, un editor o una revisión legal.

## Inicio rápido

Necesitas Python 3.11 o superior. Para las ruedas de PyTorch, Python 3.11–3.12 es la opción más sencilla.

```bash
git clone https://github.com/rdxhemadri/Fake-News-Detection-System.git
cd Fake-News-Detection-System
./scripts/quickstart.sh --ml       # un comando: venv + dependencias + .env + inicia la app
```

O instala a mano:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-ml.txt # añade los modelos locales de lenguaje
cp .env.example .env               # opcional: edita la configuración; .env se lee automáticamente
python app.py                      # o: make run
```

Abre <http://127.0.0.1:5000>.

### Paquete de PyPI

```bash
pip install fake-news-detection-system         # ligero: app web, CLI y procedencia de medios
pip install "fake-news-detection-system[ml]"   # añade modelos locales de lenguaje y medios
fnd serve                                      # inicia la app web en 127.0.0.1:5000
```

### Docker

```bash
cp .env.example .env   # añade secretos aquí si los usas; nunca lo subas a Git
docker compose up -d --build
curl -s http://127.0.0.1:5000/livez
```

La imagen de Docker incluye FFmpeg, Redis y Pillow para el análisis de medios. Primero descarga los modelos al usarlos.

### Ejemplos de CLI

```bash
python -m fnd check "The central bank left interest rates unchanged on Thursday and said inflation remained in range."
python -m fnd check --url https://example.com/news/story --json
python -m fnd media photo.jpg --json
python -m fnd version
```

La salida JSON incluye la etiqueta, la confianza, la evidencia, las señales separadas de IA/clickbait, la sátira y el recorrido de etapas. `fnd check --jsonl articles.jsonl` procesa un artículo por línea.

## Limitaciones

- La prueba de referencia tiene solo 50 elementos y depende de los resultados de búsqueda del día; úsala para encontrar fallos, no para afirmar una precisión general.
- La confianza no está calibrada y la puntuación de un modelo no demuestra que una afirmación sea verdadera o falsa.
- La mayoría de los modelos y reglas están centrados en inglés; el rendimiento en otros idiomas es limitado y debe medirse antes de confiar en él.
- La sátira tiene su propia etiqueta y nunca se fuerza a `Real` o `Fake`.
- Las comprobaciones de medios (hashes, metadatos, C2PA, modelo opcional de imagen y videos) son señales, no prueba forense. Los modelos opcionales tienen licencias propias y algunas son no comerciales.
- No uses este sistema como única base para moderación, publicación o decisiones legales. Lee las [limitaciones completas](../../README.md#limitations) y la [inventario de licencias](../../MODEL_LICENSES.md).
