# QL-ECNMetrics

Laboratorio de econometría para macOS en español. La versión 0.1.3 combina un panel interactivo de regresión con un editor de 88 herramientas y 42 recorridos.

## Primer análisis

1. Abre QL-ECNMetrics.app y entra en **Explorar**. El ejemplo inicial simula 120 observaciones de ingreso y consumo.
2. Elige **Importar CSV** para usar datos propios. El panel admite hasta 2 MB y 50 000 pares numéricos, con encabezados únicos, punto decimal y separadores de coma, tabulador o punto y coma. Revisa el número de filas omitidas. El gráfico muestrea los puntos cuando hay más de 1 800 pares. La estimación usa todos los pares válidos.
3. Selecciona la respuesta Y y la explicativa X. Alterna entre ajuste y residuos. **Crear flujo** lleva la muestra al editor con descriptivos, regresión, dispersión y diagnósticos.
4. Consulta **Resultados** e **Informe**. En **Informe**, pulsa **Guardar PDF** y elige una carpeta. La app exporta el informe en A4 con texto seleccionable y numeración «Página X de Y». La portada usa los datos del proyecto. El índice enlaza cada paso y sección con su página y se actualiza al exportar. Los gráficos tienen fondo blanco y colores de alto contraste para imprimir. Las tablas y los gráficos pasan a la página siguiente si falta espacio. Las tablas más altas que una página se dividen por filas completas y repiten los encabezados. Las vistas previas de más de ocho columnas repiten la primera columna en cada grupo. Puedes comprobar la versión en la barra superior y en el pie del PDF. Guarda desde **Proyectos** antes de salir. Exporta JSON para conservar una copia independiente. Los proyectos con CSV pueden incluir los datos originales.

## Compilar en un Mac

Se ha probado en Apple Silicon. Se necesitan las herramientas de Xcode, Rust con Cargo y Node.js 22.22.3 con npm. Usa la distribución oficial de Node para evitar dependencias dinámicas externas.

```sh
npm ci
npm run lint
npm test
cargo test
npm run macos
node scripts/smoke.mjs
open build/macOS/QL-ECNMetrics.app
```

El paquete incluye Node y el ejecutable de Rust. La firma es local ad hoc y no está notarizado. Para generar la imagen de disco usa `hdiutil create -volname QL-ECNMetrics -srcfolder build/macOS -format UDZO build/QL-ECNMetrics.dmg`. Para desarrollo web ejecuta `npm run dev` y abre http://127.0.0.1:3000.

## Arquitectura y procedencia

- Swift, AppKit y WebKit gestionan la ventana y los diálogos. El panel nativo invoca el binario Rust por entrada estándar. Calcula mínimos cuadrados con constante, R², RMSE y error estándar HC3 de la pendiente. La versión web de desarrollo accede al binario mediante el servicio local.
- [QL-Economtrcs-G](https://github.com/rmrodriguezgit/QL-Economtrcs-G) en f60149f aporta el editor React, el motor TypeScript, las pruebas, el tutor por reglas y los adaptadores de datos. El servicio empaquetado escucha en 127.0.0.1:43871 y requiere una cabecera de sesión para la API. El guardado usa el almacenamiento local de WebKit.
- [QL-EconometricsIA](https://github.com/rmrodriguezgit/QL-EconometricsIA) en 5f3a381 aporta los recorridos C01, C03, C09 y C10 de **Quantlabs IA** y los procesos generadores de regresión simple y múltiple. Se adaptaron puertos, parámetros y posiciones. Las simulaciones usan el generador del editor, por lo que la misma semilla puede dar filas distintas a NumPy.
- Esta versión no incorpora el motor Python completo, los 157 nodos del original ni Qwen/Ollama. La IA de nube está desactivada en la app de escritorio. Las fuentes externas requieren conexión y algunas admiten datos simulados de respaldo. Revisa la procedencia indicada en cada salida.

## Verificación

La batería cubre los recorridos del catálogo y las pruebas unitarias del motor. El ejemplo inicial da pendiente 0,7000, R² 0,8137 y RMSE 9,072. El RMSE divide la suma de cuadrados residual entre n. Las bandas clásicas utilizan los grados de libertad residuales. Las pruebas automáticas no garantizan la disponibilidad o exactitud de cada proveedor de datos externo.
