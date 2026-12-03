# Bitácora de uso de IA

Obligatoria según la guía docente. Vale **4 puntos de E2**.

**No se puntúa usar poco.** Se puntúa el criterio: una entrada que dice
«se lo pedimos, nos dio esto, lo rechazamos porque…» vale más nota que no
haber usado ninguna herramienta.

**La línea roja:** la IA se puede usar para comprender y generar código,
citándola. **No** para el análisis automático de los resultados ni para la
discusión reflexiva sobre el trabajo. Eso es lo que evalúa la asignatura, y se
comprueba en la defensa.

---

| Tarea | Herramienta | Qué devolvió | Qué hicimos y por qué |
|---|---|---|---|
| Papers and Research | AlphaXiv | Resúmenes y explicaciones de los trabajos sobre DDPM, DDIM y classifier-free guidance (CFG), incluidos sus objetivos y métodos. | Los usamos como orientación para localizar y comprender los artículos originales. Contrastamos las ideas con los papers citados en el README; las decisiones de implementación y la interpretación de resultados son nuestras. |
| Planning and Research | Claude web CLI (Sonnet 5.5) | Propuestas para organizar la replicación, el pipeline compartido y las configuraciones para MNIST, CIFAR-10 y los modelos U-Net/DiT. | Las usamos como apoyo para estructurar el trabajo y las contrastamos con los requisitos del proyecto. Conservamos las decisiones compatibles con el alcance y los recursos disponibles; no delegamos en la IA el análisis ni la discusión de los resultados. |
| Debugging | GitHub Copilot (GPT-5.6 Luna) | Hipótesis sobre causas de errores y sugerencias de comprobaciones para el pipeline de difusión y sus configuraciones. | Tratamos las respuestas como hipótesis, no como diagnósticos. Comprobamos los cambios con el código y los tests, y solo conservamos los que resolvían el problema sin alterar el comportamiento esperado. |
| Development | GitHub Copilot (GPT-5.6 Luna) | Sugerencias y borradores de código para el pipeline de entrenamiento/evaluación, los modelos y sus tests. | Revisamos e integramos las propuestas de forma selectiva, manteniendo compatibilidad con los checkpoints y configuraciones existentes. Verificamos el comportamiento con tests; la evaluación de métricas y su interpretación quedan a nuestro cargo. |
| Autocompletion | GitHub Copilot (GPT-5.6 Luna) | Completados de código y sugerencias locales de nombres, argumentos y estructuras repetitivas. | Aceptamos o modificamos cada sugerencia tras revisarla; no se incorporó código automáticamente sin comprobarlo. |
| Bug fixing and doc alignment (`guidance_scale: 0.0` sampling, `--solo-evaluar` with the MNIST evaluator checkpoint, README/AGENTS.md/W&B consistency) | Claude Code (Sonnet 5.5) | Patches in `diffusion_utils.py`, `diffusion_loop.py`, `ddpm_utils.py` and `run.py`, new regression tests and rewritten AGENTS.md/README sections. | Reviewed the diff and ran `pytest tests/ -q`; checked that the new `--solo-evaluar` test fails without the `run.py` fix. Kept the guidance convention (`1` = conditional only) and made unconditional models ignore the scale instead of changing the maths. |

---