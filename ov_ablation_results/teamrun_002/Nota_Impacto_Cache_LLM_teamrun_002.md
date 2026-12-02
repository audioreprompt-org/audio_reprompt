# Nota de Soporte: Por qué el Caché LLM No Afecta las Conclusiones ni Requiere Re-ejecutar B2/B3

> Documento complementario de [Analisis_Agregado_B2_B3_teamrun_002.md](Analisis_Agregado_B2_B3_teamrun_002.md). Explica de forma intuitiva por qué la reutilización del caché de respuestas del LLM (`data/ablations/.cache`) observada en `teamrun_002` **no invalida ningún resultado** ni justifica repetir las corridas.

---

## 1. ¿Faltan datos independientes en las variantes evaluadas? **No**

El conjunto total de prompts crudos del proyecto contiene **260 escenas** (`data/raw/user/raw_prompts.csv`). Al ejecutar 4 corridas estratificadas de 120 prompts (`seed = 42, 43, 44, 45`):

- Se cubrieron **244 escenas distintas** (**94%** de todo el universo disponible).
- Las otras **236 observaciones** ($480 - 244$) corresponden a escenas que salieron sorteadas en más de una semilla.

El caché actuó de forma selectiva:
1. **Entre variantes distintas (`B2a` vs `B2b`, o `B3a`, `B3b`, `B3c`, `B3f`) nunca se compartió caché**: `_cache_key()` incluye las dimensiones filtradas, el modificador del prompt de sistema y `reasoning_effort`. Cada variante generó **244 reprompts propios e independientes** (0% de solapamiento textual entre variantes).
2. **Sólo hubo reutilización en dos puntos**:
   - Cuando un mismo prompt volvió a salir en otra semilla dentro de la **misma** variante (reutilizó su texto previo, pero sintetizó un **audio nuevo** en Kaggle).
   - En el control A/A (`B3g`), que al tener idénticos parámetros que `B3b` leyó sus textos cacheados y sólo regeneró el audio.

---

## 2. Eliminar las repeticiones entre semillas deja intactas todas las decisiones

Para descartar que las repeticiones cacheadas inflaran artificialmente el tamaño muestral ($N = 480$), se promediaron primero las apariciones repetidas de cada `id_prompt`, evaluando únicamente los **$N = 244$ prompts únicos** (1 prompt = 1 llamada independiente al LLM por variante):

| Contraste | Métrica | Agrupado ($N = 480$) | Prompts únicos ($N = 244$) | ¿Cambia la conclusión? |
|---|---|---|---|---|
| `B2b − B2a` | `rep` | $+0.0314$ ($p = 1.3\times10^{-4}$) | $+0.0276$ ($p = 0.0091$) | **No** (`B2b` sigue superando a `B2a`) |
| `B2b − B2a` | `cross` | $+0.0090$ ($p = 0.010$) | $+0.0106$ ($p = 0.0118$) | **No** |
| `B3a − B3b` | `rep` | $-0.0325$ ($p_{\text{Holm}} = 5.4\times10^{-4}$) | $-0.0356$ ($p_{\text{Holm}} = 0.0032$) | **No** (`B3a` sigue siendo inferior) |
| `B3f − B3b` | `rep` | $-0.0368$ ($p_{\text{Holm}} = 2.8\times10^{-4}$) | $-0.0427$ ($p_{\text{Holm}} = 0.0015$) | **No** (`B3f` sigue siendo inferior) |
| `B3c − B3b` | `rep` | $+0.0012$ ($p = 0.90$) | $-0.0023$ ($p = 0.84$) | **No** (empate) |
| `B3f − B3b` | `cross` (TOST $\pm 0.01$) | $p_{\text{TOST}} = 0.0086$ | $p_{\text{TOST}} = 0.0269$ | **No** (equivalencia confirmada) |

*(Tablas completas en [B2_unique_prompts_sensitivity.csv](agg_outputs/B2_unique_prompts_sensitivity.csv) y [B3_unique_prompts_sensitivity.csv](agg_outputs/B3_unique_prompts_sensitivity.csv)).*

---

## 3. Por qué el caché en `B3g` (control A/A) tampoco cambia los veredictos

El control A/A (`B3g` vs `B3b`) funciona únicamente como una **vara de referencia del ruido de fondo**. La varianza total de repetir el pipeline sin cambios suma dos componentes independientes:

$$
\sigma^2_{\text{A/A total}} = \sigma^2_{\text{LLM}} + \sigma^2_{\text{MusicGen}}
$$

Al reutilizar el texto de `B3b`, `B3g` tuvo $\sigma^2_{\text{LLM}} = 0$ y midió sólo $\sigma^2_{\text{MusicGen}}$. Si se repitiera `B3g` sin caché, la vara de ruido **sólo podría subir, nunca bajar**:

- **Contrastes no significativos** (p. ej. `B3c − B3b` en `_cross`, $\Delta = -0.0061$): ya quedaron por debajo del piso de solo-audio ($\approx 0.007\text{--}0.009$). Un piso más alto los dejaría aún más dentro del ruido.
- **Contrastes significativos** (`B2b − B2a`, `B3a − B3b` y `B3f − B3b` en `rep`): como comparan variantes que **sí** generaron textos distintos en el LLM, el error estándar de sus pruebas pareadas ($SE \approx 0.011$ en $N = 244$) **ya incorpora tanto $\sigma^2_{\text{LLM}}$ como $\sigma^2_{\text{MusicGen}}$**, y las diferencias observadas siguen siendo de 3 a 4 veces mayores que ese error ($p \le 0.009$).

---

## 4. Conclusión práctica

- **No es necesario re-ejecutar B2 ni B3**: las decisiones de ingeniería (`B2b` candidata sin filtro y `B3b` configuración por defecto) son estadísticamente sólidas con los datos actuales.
- **Ajuste sólo para futuros experimentos**: si más adelante se diseña una nueva ablación con control A/A o se desea reportar por separado la variabilidad textual del LLM, basta con excluir `.cache/` en `.dvcignore` e incluir un identificador de réplica (`cache_salt`) en la variante A/A (ejecutando únicamente `VARIANTS=B3g` en una semilla si algún día se requiriera ese dato aislado, con 95% menos costo).
