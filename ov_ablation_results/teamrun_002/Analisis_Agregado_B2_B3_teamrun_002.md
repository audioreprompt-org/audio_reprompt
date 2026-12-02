# Análisis Agregado Multi-Run — Ablaciones B2 y B3 (teamrun_002)

> **Alcance**: 4 runs de B2 + 4 runs de B3 (`seed = 42, 43, 44, 45`, `sample_size = 120`, `prompt_version = V3`, modelo `gpt-5.6-luna`), ejecutados tras las recomendaciones de [Ablations_Run_Recommendations.md](../teamrun_001/Ablations_Run_Recommendations.md). Los runs de teamrun_001 (`R20261116_234152`, `R20261117_021911`) sólo se citan como referencia histórica y **no** se incluyen en el agregado.
>
> **Reproducibilidad**: todas las cifras se recalculan a partir de los CSV por `id_prompt` de `data/ablations/scores/` y `data/ablations/analysis/nlp_<RUN>/` con el script [aggregate_teamrun_002.py](scripts/aggregate_teamrun_002.py). Los resultados tabulares están en [agg_outputs/](agg_outputs/).
>
> ```bash
> uv run python ov_ablation_results/teamrun_002/scripts/aggregate_teamrun_002.py
> ```

## Índice

- [0. Resumen ejecutivo](#0-resumen-ejecutivo)
- [1. Diseño, datos y métricas](#1-diseño-datos-y-métricas)
- [2. Metodología estadística](#2-metodología-estadística)
- [3. Hallazgo transversal: piso de ruido de generación de audio](#3-hallazgo-transversal-piso-de-ruido-de-generación-de-audio)
- [4. Ablación B2 — Filtro de dimensiones](#4-ablación-b2--filtro-de-dimensiones)
- [5. Ablación B3 — Creatividad y reasoning effort](#5-ablación-b3--creatividad-y-reasoning-effort)
- [6. Comparación con teamrun_001](#6-comparación-con-teamrun_001)
- [7. Observaciones sobre la validez de las métricas](#7-observaciones-sobre-la-validez-de-las-métricas)
- [8. Limitaciones](#8-limitaciones)
- [9. Recomendaciones](#9-recomendaciones)
- [Anexo A. Runs incluidos](#anexo-a-runs-incluidos)
- [Anexo B. Archivos generados](#anexo-b-archivos-generados)

---

## 0. Resumen ejecutivo

| Hipótesis | Métrica primaria $\text{CLAP}(\text{prompt}, \text{audio}_{\text{rep}})$ (`_cross`) | Métrica secundaria $\text{CLAP}(\text{rep}, \text{audio}_{\text{rep}})$ | Veredicto (Reglas §3/§4.3 + Conjunta `a + b` §2) |
|---|---|---|---|
| **H-B2** (sin filtro ≠ filtro) | $\Delta = +0.0090$, $p_{\text{mixto}} = 0.0092$ (4/4 runs +); dentro de banda de ruido de batch ($p_{\text{adj}} = 0.078$) | $\Delta = +0.0314$, $p_{\text{Holm}} = 1.3\times10^{-4}$; robusto ($p_{\text{adj}} = 8.4\times10^{-4}$), 4/4 runs | **Bajo Regla Conjunta `a + b` (§2) gana `B2b`** (+`rep`, +diversidad, sin degradar `_cross`); **`B2a`** sólo se justifica si prima el ahorro de tokens de entrada (§3) |
| **H-B3.0** (A/A: `B3g` vs `B3b`) | $\Delta = -0.0069$, $p_{\text{Holm}} = 0.26$ | $\Delta = +0.0022$, $p = 0.73$ | Ruido de audio no nulo: hasta $0.019$ por run en `_cross` y $0.026$ en `rep` |
| **H-B3.1** (prompt creativo `B3c` < `B3b`) | $\Delta = -0.0061$, $p_{\text{Holm}} = 0.26$ ($0.22$ con $m=3$); magnitud ≤ ruido A/A | $\Delta = +0.0012$, $p = 0.90$ | **No confirmada** (ni degradación significativa ni equivalencia demostrada) |
| **H-B3.2** (prompt determinista `B3a` < `B3b`) | Equivalente: TOST $p = 0.012$ ($\pm 0.01$) | $\Delta = -0.0325$, $p_{\text{Holm}} = 5.4\times10^{-4}$ | **Confirmada en `rep`**: `B3a` es inferior y no aporta ventaja (§4.3.3) |
| **H-B3.3** (`reasoning_effort=none`, `B3f` ≈ `B3b`) | **Equivalente**: TOST $p = 0.0086$, IC 90% $[-0.0045, 0.0073]$ ($p = 0.027$ en $N=244$ únicos) | $\Delta = -0.0368$, $p_{\text{Holm}} = 2.8\times10^{-4}$, 4/4 runs | **Cumple §4.3.4 en `_cross`** (válida si prima latencia/costo), pero **pierde bajo Regla Conjunta `a + b` (§2)** → mantener **`B3b`** por defecto |

> [!NOTE]
> **Nota de diseño sobre el caché LLM (sin impacto en las decisiones)**: `data/ablations/.cache` se sincronizó vía DVC, por lo que `B3g` (A/A) reutilizó los textos de `B3b`, `B2a` compartió textos con `B3b` por semilla y los 166 prompts repetidos entre semillas reutilizaron el texto de su propia variante. **Esto no afecta las conclusiones ni requiere re-ejecutar B2 o B3**: entre variantes distintas hubo **0% de caché compartido** sobre **244 prompts únicos** (94% del dataset total), colapsar a esos $N=244$ únicos mantiene intactos todos los resultados, y sumar varianza del LLM a `B3g` sólo elevaría el piso de ruido. Véase el detalle en [Nota_Impacto_Cache_LLM_teamrun_002.md](Nota_Impacto_Cache_LLM_teamrun_002.md).

---

## 1. Diseño, datos y métricas

### 1.1 Muestra

| Característica | Valor |
|---|---|
| Runs por ablación | 4 (`seed = 42…45`) |
| Observaciones pareadas por variante | $N = 4 \times 120 = 480$ |
| Prompts únicos | 244 (de 260 disponibles) |
| Reutilización de prompts entre semillas | 78 aparecen en 1 run, 104 en 2, 54 en 3 y 8 en los 4 |
| Estratificación | 30 prompts por `taste` (sweet, sour, salty, bitter) por run |
| Hash de muestra | Idéntico entre B2 y B3 para la misma semilla (p. ej. `7f7f1564…` para `seed=42`) |

Como los prompts se repiten entre semillas, las 480 observaciones **no son independientes**. Por eso el análisis principal es un **modelo lineal mixto con efecto aleatorio de prompt** (§2.4), y las pruebas pareadas agrupadas se presentan como complemento.

### 1.2 Métricas

| Símbolo | Archivo | Definición |
|---|---|---|
| $\text{CLAP}_{\text{rep}}$ | `clap_score_results_reprompt_outputs_*.csv` | $\cos(\text{reprompt}, \text{audio}_{\text{reprompt}})$ — fidelidad del audio al reprompt (secundaria) |
| $\text{CLAP}_{\text{cross}}$ | `*_cross.csv` | $\cos(\text{prompt original}, \text{audio}_{\text{reprompt}})$ — alineación con la intención del usuario (**primaria**) |
| $\text{CLAP}_{\text{raw}}$ | `*_raw.csv` | $\cos(\text{prompt original}, \text{audio}_{\text{prompt}})$ — baseline real (`source=raw_ablations`) |
| NLP por fila | `nlp_rows_*.csv` | `mattr`, `musical_vocab_density`, `semantic_sim_raw_rep`, `distinctiveness_cos_dist`, `word_count_reprompt` |
| NLP de corpus | `nlp_eval_*.csv` | `corpus_distinct_1/2`, `self_bleu` (↓), `inter_prompt_cos_dist` (↑) |

**Criterio rector ([Ablations_Run_Recommendations.md](../teamrun_001/Ablations_Run_Recommendations.md), §2–§4)**:
1. **Reglas específicas sobre `_cross.csv` (§3 y §4.3)**: evalúan cambios o equivalencia ($\lvert\Delta\rvert < 0.01$ vía TOST) en $\text{CLAP}_{\text{cross}}$ respecto al piso de ruido A/A (`B3b − B3g`).
2. **Regla de Decisión Conjunta `a + b` (§2)**: debido a la baja sensibilidad estructural de $\text{CLAP}_{\text{cross}}$ ($\sim 0.11$ entre texto culinario y audio instrumental), se exige **(a)** ganancia neta $\text{CLAP}_{\text{rep}} - \text{CLAP}_{\text{raw}} > 0$ sin degradar $\text{CLAP}_{\text{cross}}$, y **(b)** maximizar $\text{CLAP}_{\text{rep}}$ por encima del piso de ruido A/A preservando diversidad inter-prompt (`Distinct-2`, `Dist. Coseno Inter-Prompt`, bajo `Self-BLEU-4`), riqueza léxica (`MATTR-15`) y densidad de vocabulario musical (`musical_vocab_density`).

---

## 2. Metodología estadística

### 2.1 Contrastes pareados

Para cada par de variantes $(A, B)$ y cada prompt $k$ del run $j$:

$$
d_{jk} = \text{CLAP}_{A,jk} - \text{CLAP}_{B,jk}, \qquad \bar{d} = \frac{1}{N}\sum_{j,k} d_{jk}, \qquad d_z = \frac{\bar{d}}{s_d}
$$

Se reporta la prueba $t$ pareada, Wilcoxon de rangos con signo, un **Wilcoxon estratificado por run** (recomendado en §5 de teamrun_001), que suma los estadísticos $W^{+}$ de cada run:

$$
Z = \frac{\sum_{j} \left( W_j^{+} - \tfrac{n_j (n_j + 1)}{4} \right)}{\sqrt{\sum_j \operatorname{Var}(W_j^{+})}}
$$

y como análisis de sensibilidad sin pseudorreplicación entre semillas, el contraste pareado sobre los **$N = 244$ prompts únicos** (promediando previamente las apariciones repetidas de cada `id_prompt`).

### 2.2 Corrección por comparaciones múltiples

Corrección de **Holm** ($\alpha = 0.05$) dentro de cada familia (ablación × métrica): 1 contraste en B2 y 4 contrastes en B3 (`B3a`, `B3c`, `B3f`, `B3g` contra `B3b`, consistente con `models/ablation_analysis.py`). También se verificó la familia de **3 contrastes** de tratamiento (`B3a`, `B3c`, `B3f` vs `B3b`, tratando `B3g` por separado como calibración A/A según §2/§4.3 de teamrun_001); ninguna decisión cambia entre $m=3$ y $m=4$.

### 2.3 Meta-análisis entre runs

Cada run aporta $\hat{\Delta}_j$ con error estándar $SE_j$. Se combinan con efectos fijos (pesos $w_j = 1/SE_j^2$) y aleatorios (DerSimonian–Laird). La heterogeneidad se mide con:

$$
Q = \sum_j w_j \left(\hat{\Delta}_j - \hat{\Delta}_{FE}\right)^2, \qquad I^2 = \max\left(0, \frac{Q - (k-1)}{Q}\right)
$$

### 2.4 Modelo lineal mixto (análisis principal)

Exactamente como se especificó en [Ablations_Run_Recommendations.md](../teamrun_001/Ablations_Run_Recommendations.md) (§5), con efectos aleatorios cruzados de run y prompt estimados por REML (`powell + lbfgs`, convergencia verificada `converged = True` en los 4 modelos):

$$
\text{CLAP}_{ijk} = \beta_0 + \beta_{\text{variante}(i)} + u_{\text{run}(j)} + v_{\text{prompt}(k)} + \varepsilon_{ijk}
$$

$$
u_j \sim \mathcal{N}(0, \sigma^2_{\text{run}}), \qquad v_k \sim \mathcal{N}(0, \sigma^2_{\text{prompt}}), \qquad \varepsilon_{ijk} \sim \mathcal{N}(0, \sigma^2)
$$

La referencia es `B2a` en B2 y `B3b` en B3. Para B3 se reporta además un test de Wald omnibus del factor variante (y se comprobó que añadir un efecto aleatorio `variante × prompt` para absorber textos cacheados entre semillas mantiene intacta la significancia de todos los contrastes).

### 2.5 Equivalencia (TOST)

Con margen $\delta = 0.01$, como se fijó en las recomendaciones:

$$
H_0: \lvert \Delta \rvert \ge \delta \quad \text{vs.} \quad H_1: \lvert \Delta \rvert < \delta, \qquad p_{\text{TOST}} = \max(p_{\text{inf}}, p_{\text{sup}})
$$

Se declara equivalencia si $p_{\text{TOST}} < 0.05$, lo que equivale a que el IC 90% de $\Delta$ quede dentro de $(-\delta, +\delta)$.

### 2.6 Ajuste por piso de ruido de audio

Las pruebas por prompt sólo capturan el ruido **ítem a ítem**. El ruido de **batch** (cada variante × run se sintetiza en un lote propio en Kaggle) desplaza la media de un lote completo. Se estima con las dos réplicas de texto idéntico (§3), bajo $H_0: E[d_r] = 0$:

$$
\hat{\tau}^2_{\text{batch}} = \frac{1}{R}\sum_{r=1}^{R}\left(\bar{d}_r^{\,2} - SE_r^2\right), \qquad SE_{\text{adj}} = \sqrt{SE^2 + \frac{\hat{\tau}^2_{\text{batch}}}{4}}
$$

donde $R = 8$ (2 pares × 4 runs). $p_{\text{adj}}$ usa $z = \bar{d}/SE_{\text{adj}}$.

---

## 3. Hallazgo transversal: piso de ruido de generación de audio

### 3.1 Evidencia de identidad textual

| Par | `seed=42` | `seed=43` | `seed=44` | `seed=45` |
|---|---|---|---|---|
| `B3g` vs `B3b` (A/A explícito) | 100% textos idénticos | 100% | 100% | 100% |
| `B2a` vs `B3b` (misma configuración, otro experimento) | 100% | 100% | 100% | 100% |
| `B2a` vs `B2b` | 0% | 0% | 0% | 0% |

Esto se confirma porque **todas** las métricas NLP de `B3g` son idénticas a las de `B3b` ($\Delta = 0$, $s_d = 0$) y las de `B2a` coinciden con las de `B3b` en cada semilla. Asimismo, para los **166 prompts muestreados en $\ge 2$ semillas**, cada variante reutilizó el texto cacheado en `data/ablations/.cache` (100% de identidad inter-semilla dentro de la misma variante, y **0% entre variantes distintas** `B2a/B2b` o `B3a/B3b/B3c/B3f`). Por ello, los 244 prompts únicos aportan 244 llamadas LLM genuinamente independientes por variante.

### 3.2 Magnitud del ruido de audio (texto idéntico, audio regenerado)

| Métrica | Par | $\Delta$ s42 | $\Delta$ s43 | $\Delta$ s44 | $\Delta$ s45 | $SE$ por run |
|---|---|---|---|---|---|---|
| `cross` | `B3g − B3b` | −0.0186 | −0.0133 | +0.0011 | +0.0031 | ≈0.007 |
| `cross` | `B2a − B3b` | −0.0076 | −0.0099 | −0.0123 | +0.0036 | ≈0.007 |
| `rep` | `B3g − B3b` | −0.0128 | +0.0057 | −0.0104 | +0.0263 | ≈0.013 |
| `rep` | `B2a − B3b` | −0.0211 | +0.0028 | −0.0106 | +0.0200 | ≈0.012 |

| Estimador | `rep` | `cross` |
|---|---|---|
| $\hat{\tau}_{\text{batch}}$ (DE del contraste por lote) | **0.0094** | **0.0075** |
| $\max \lvert \bar{d}_r \rvert$ por run | 0.0263 | 0.0186 |
| Media de $\lvert \bar{d}_r \rvert$ por run | 0.0137 | 0.0087 |
| Agrupado `B3g − B3b` (N=480) | +0.0022 ($p = 0.73$) | −0.0069 ($p = 0.064$; mixto $p = 0.047$ sin corregir) |
| Agrupado `B2a − B3b` (N=480) | −0.0022 ($p = 0.72$) | −0.0066 ($p = 0.055$) |
| Correlación por ítem entre réplicas ($r$) | 0.57–0.66 | 0.61–0.74 |

**Observaciones**

1. Con texto idéntico, dos síntesis de audio difieren en media hasta $0.019$ (`cross`) y $0.026$ (`rep`) en un run de $N=120$. Agrupando 4 runs, quedan diferencias de $\approx 0.007$ en `cross` que **rozan la significancia nominal** ($p \approx 0.05$) en las dos réplicas independientes.
2. Por lo tanto, **cualquier diferencia agrupada $\lvert\Delta_{\text{cross}}\rvert \lesssim 0.01$ es indistinguible del ruido de audio**, aunque una prueba por ítem la marque como significativa.
3. La correlación por ítem entre réplicas ($r \approx 0.6$–$0.7$) muestra que **≈35–45% de la varianza** por prompt de CLAP se debe a la síntesis estocástica del audio y no al texto.

---

## 4. Ablación B2 — Filtro de dimensiones

**Variantes**: `B2a` = filtro `emotion, taste, texture` (producción); `B2b` = todas las dimensiones.

### 4.1 Hipótesis

- $H_0^{B2}$: $\mu_{\text{B2b}} - \mu_{\text{B2a}} = 0$ en $\text{CLAP}_{\text{cross}}$ (y en $\text{CLAP}_{\text{rep}}$).
- $H_1^{B2}$: $\mu_{\text{B2b}} - \mu_{\text{B2a}} \neq 0$.
- **Regla de decisión pre-registrada** (teamrun_001, §3): *si $\Delta_{\text{cross}}(\text{B2b} - \text{B2a})$ es nula o negativa, se mantiene `B2a`.*

### 4.2 Estadísticas descriptivas

| Variante | $\text{CLAP}_{\text{rep}}$ (DE) | $\text{CLAP}_{\text{cross}}$ (DE) | $\text{CLAP}_{\text{raw}}$ |
|---|---|---|---|
| `B2a` (filtro) | 0.2152 (0.153) | 0.1093 (0.097) | 0.1305 |
| `B2b` (sin filtro) | **0.2466** (0.154) | **0.1183** (0.102) | 0.1305 |

Medias por run:

| Seed | `B2a` rep | `B2b` rep | `B2a` cross | `B2b` cross | raw |
|---|---|---|---|---|---|
| 42 | 0.2122 | 0.2495 | 0.1113 | 0.1225 | 0.1332 |
| 43 | 0.2214 | 0.2368 | 0.1044 | 0.1115 | 0.1184 |
| 44 | 0.2052 | 0.2444 | 0.1068 | 0.1153 | 0.1390 |
| 45 | 0.2221 | 0.2558 | 0.1147 | 0.1240 | 0.1312 |

### 4.3 Estadísticas inferenciales (`B2b − B2a`)

*(Nota de signo: los reportes individuales `hallazgos_B2_*.md` tabulan `B2a − B2b`; aquí se tabula `B2b − B2a` siguiendo la regla de decisión de teamrun_001 §3).*

| Prueba | $\text{CLAP}_{\text{rep}}$ | $\text{CLAP}_{\text{cross}}$ |
|---|---|---|
| $\bar{d}$ [IC 95%] ($N = 480$) | **+0.0314** [0.0155, 0.0474] | **+0.0090** [0.0021, 0.0159] |
| $t$ pareado ($p$) | 3.86 ($1.3\times10^{-4}$) | 2.57 (0.010) |
| Wilcoxon estratificado por run ($p$) | $8.2\times10^{-5}$ | 0.020 |
| Sensibilidad prompts únicos ($N = 244$): $\bar{d}$ ($p_t$ / $p_W$) | **+0.0276** (0.0091 / 0.0028) | **+0.0106** (0.0118 / 0.0090) |
| $d_z$ | 0.18 | 0.12 |
| % prompts con $d > 0$ | 58.1% | 55.0% |
| Modelo mixto $\hat\beta$ [IC 95%] ($p$) | +0.0314 [0.0169, 0.0459] ($2.1\times10^{-5}$) | +0.0090 [0.0022, 0.0158] ($0.0092$) |
| Meta-análisis EF ($p$), $I^2$ | +0.0294 ($2.4\times10^{-4}$), 0% | +0.0091 ($0.0092$), 0% |
| Consistencia de signo entre runs | 4+/0− | 4+/0− |
| **Ajustado por ruido de batch** [IC 95%] ($p_{\text{adj}}$) | [0.0130, 0.0499] (**$8.4\times10^{-4}$**) | [−0.0010, 0.0191] (**0.078**) |
| TOST $\pm0.01$: IC 90%, $p_{\text{TOST}}$ | — | [0.0032, 0.0148], 0.39 (no equivalente) |

Contraste por run:

| Seed | $\Delta_{\text{rep}}$ ($p$) | $\Delta_{\text{cross}}$ ($p$) |
|---|---|---|
| 42 | +0.0373 (0.034) | +0.0112 (0.116) |
| 43 | +0.0154 (0.264) | +0.0071 (0.323) |
| 44 | +0.0393 (0.027) | +0.0086 (0.264) |
| 45 | +0.0337 (0.041) | +0.0092 (0.140) |

### 4.4 Ganancia frente al baseline

| Variante | $\text{rep} - \text{raw}$ ($d_z$, % mejora) | $\text{cross} - \text{raw}$ ($d_z$, % mejora) |
|---|---|---|
| `B2a` | +0.0848 ($p < 10^{-20}$; 0.48; 69.0%) | −0.0212 ($p = 5\times10^{-8}$; −0.25; 38.5%) |
| `B2b` | **+0.1162** ($p < 10^{-34}$; **0.65**; **75.8%**) | −0.0122 ($p = 0.002$; −0.14; 43.1%) |

### 4.5 Diversidad y estructura NLP

| Métrica (corpus, media de 4 runs) | `B2a` | `B2b` | Dirección |
|---|---|---|---|
| Distinct-2 ↑ | 0.398 | **0.438** | B2b +10% (4/4 runs) |
| Self-BLEU-4 ↓ | 0.520 | **0.483** | B2b menos plantilla (4/4 runs) |
| Dist. coseno inter-prompt ↑ | 0.252 | 0.256 | ≈ |
| Densidad de vocabulario musical | **0.202** | 0.193 | B2a +0.9 pp |
| Longitud del reprompt (palabras) | 87.4 | 90.1 | B2b +2.8 |

| Métrica por fila (`B2b − B2a`) | $\bar{d}$ | $p_{\text{Holm}}$ | $d_z$ |
|---|---|---|---|
| `semantic_sim_raw_rep` | +0.0261 | $<10^{-27}$ | **0.53** |
| `musical_vocab_density` | −0.0091 | $4\times10^{-6}$ | −0.21 |
| `distinctiveness_cos_dist` | +0.0040 | 0.007 | 0.12 |
| `mattr` | +0.0019 | 0.050 | 0.09 |

### 4.6 Desglose por `taste`

| Taste | $\Delta_{\text{rep}}$ ($p$) | $\Delta_{\text{cross}}$ ($p$) |
|---|---|---|
| bitter | +0.0351 (0.050) | +0.0028 (0.67) |
| salty | +0.0369 (0.026) | +0.0066 (0.33) |
| sour | +0.0193 (0.18) | +0.0131 (0.12) |
| sweet | +0.0344 (0.040) | +0.0136 (0.036) |

### 4.7 Resultado

- **$H_0^{B2}$ se rechaza en $\text{CLAP}_{\text{rep}}$** con evidencia robusta en todas las especificaciones: consistente en 4/4 runs, sin heterogeneidad ($I^2 = 0\%$), significativo en prompts únicos ($p = 0.0091$) e incluso tras el ajuste por ruido de batch ($p_{\text{adj}} = 8.4\times10^{-4}$).
- **En $\text{CLAP}_{\text{cross}}$**: bajo las **pruebas pre-especificadas en teamrun_001 §5** (modelo mixto $p = 0.0092$, Wilcoxon estratificado $p = 0.020$, 4/4 runs positivos, y $p = 0.012$ en $N=244$ únicos), la diferencia `+0.0090` es **positiva y estadísticamente significativa** (revirtiendo el `-0.0116` del run único de teamrun_001). Sin embargo, al contrastarla contra el **piso de ruido de batch** estimado post-hoc (§2.6), queda justo dentro de la banda de ruido ($\lvert\Delta\rvert < 0.01$, $p_{\text{adj}} = 0.078$), sin ser tampoco equivalente a cero (TOST $p = 0.39$).
- **Evaluación frente a las reglas de [Ablations_Run_Recommendations.md](../teamrun_001/Ablations_Run_Recommendations.md)**:
  - **Bajo las pruebas pre-especificadas (§3 + §5)** y **bajo la Regla de Decisión Conjunta `a + b` (§2)**, **gana `B2b` (sin filtro)**: maximiza $\text{CLAP}_{\text{rep}}$ muy por encima del ruido A/A (`+0.0314`), eleva la ganancia neta sobre el baseline `raw` (`+0.1162` vs `+0.0848`, +37% relativo), mejora la diversidad inter-prompt (`Distinct-2`: `0.438` vs `0.398`; `Self-BLEU-4`: `0.483` vs `0.520`) y no degrada `_cross` (`+0.0090`), con una única cesión menor en densidad de vocabulario musical (`19.3%` vs `20.2%`).
  - **Lectura conservadora de parsimonia (§3)**: si se exige superar el piso de ruido de batch en `_cross` ($p_{\text{adj}} < 0.05$) para justificar el mayor consumo de tokens de entrada al pasar todas las dimensiones, mantener **`B2a`** sigue siendo defendible hasta medir ese sobrecosto de tokens.

### 4.8 Observaciones

1. Sin filtro, el reprompt queda semánticamente **más cerca del prompt original** (`semantic_sim_raw_rep` +0.026, $d_z = 0.53$, el efecto más grande de todo B2). Esto es coherente con el pequeño aumento en `cross`: las dimensiones adicionales arrastran contexto de la escena del usuario.
2. B2b usa algo **menos vocabulario musical** por palabra (−0.9 pp), pero logra mayor fidelidad audio↔texto. La densidad de vocabulario musical no predice la calidad de síntesis.
3. La ventaja de B2b en `rep` es transversal a los cuatro sabores (Δ entre +0.019 y +0.037). `sweet` es el único sabor con mejora nominal en `cross` ($p = 0.036$, sin corrección).
4. El costo adicional de tokens de B2b (más dimensiones en el contexto del LLM) **no se midió** en estos runs.

---

## 5. Ablación B3 — Creatividad y reasoning effort

**Variantes ejecutadas** (`VARIANTS=core+aa`): `B3a` (prompt determinista), `B3b` (default, referencia), `B3c` (prompt creativo), `B3f` (`reasoning_effort=none`), `B3g` (réplica A/A de `B3b`).

### 5.1 Estadísticas descriptivas

| Variante | $\text{CLAP}_{\text{rep}}$ (DE) | $\text{CLAP}_{\text{cross}}$ (DE) | Ganancia rep − raw ($d_z$) | Ganancia cross − raw ($d_z$) |
|---|---|---|---|---|
| `B3a` determinista | 0.1850 (0.163) | **0.1178** | +0.0545 (0.29) | −0.0127 (−0.15) |
| `B3b` default | 0.2174 (0.157) | 0.1158 | +0.0870 (0.49) | −0.0146 (−0.18) |
| `B3c` creativo | 0.2186 (0.164) | 0.1097 | +0.0881 (0.48) | −0.0207 (−0.23) |
| `B3f` effort none | 0.1806 (0.165) | 0.1172 | +0.0501 (0.27) | −0.0132 (−0.15) |
| `B3g` réplica A/A | **0.2196** (0.156) | 0.1089 | +0.0892 (0.51) | −0.0216 (−0.24) |

Las 5 variantes mejoran significativamente sobre el baseline en `rep` ($p < 10^{-8}$ en todas, Wilcoxon estratificado) y todas quedan **por debajo** del baseline en `cross` ($p \le 0.005$).

Medias por run:

| Seed | B3a rep | B3b rep | B3c rep | B3f rep | B3g rep | B3a cross | B3b cross | B3c cross | B3f cross | B3g cross |
|---|---|---|---|---|---|---|---|---|---|---|
| 42 | 0.1761 | 0.2333 | 0.2320 | 0.1951 | 0.2204 | 0.1195 | 0.1189 | 0.1130 | 0.1184 | 0.1003 |
| 43 | 0.1866 | 0.2186 | 0.2134 | 0.1786 | 0.2243 | 0.1148 | 0.1143 | 0.1131 | 0.1190 | 0.1010 |
| 44 | 0.1745 | 0.2158 | 0.1998 | 0.1771 | 0.2054 | 0.1162 | 0.1191 | 0.1039 | 0.1133 | 0.1202 |
| 45 | 0.2025 | 0.2021 | 0.2291 | 0.1715 | 0.2284 | 0.1207 | 0.1111 | 0.1089 | 0.1182 | 0.1142 |

### 5.2 Pruebas omnibus

| Prueba | $\text{CLAP}_{\text{rep}}$ | $\text{CLAP}_{\text{cross}}$ |
|---|---|---|
| Friedman (bloque = run × prompt, $n=480$, $k=5$) | $\chi^2 = 35.65$, $p = 3.4\times10^{-7}$, $W = 0.019$ | $\chi^2 = 8.57$, $p = 0.073$, $W = 0.004$ |
| Wald del modelo mixto ($gl = 4$) | $\chi^2 = 44.37$, $p = 5.4\times10^{-9}$ | $\chi^2 = 11.90$, $p = 0.018$ |

> [!NOTE]
> El Wald significativo en `cross` se explica por `B3g` y `B3c`, y `B3g` es una réplica exacta de `B3b`. Por eso **no puede interpretarse como un efecto de la manipulación**; es una manifestación del ruido de batch descrito en §3.

### 5.3 Tabla integrada de contrastes vs. `B3b` (N = 480)

**$\text{CLAP}_{\text{rep}}$**

| Contraste | $\bar{d}$ [IC 95%] | $d_z$ | $p_{\text{Holm}}$ ($t$) | $p_{\text{Holm}}$ (Wilcoxon estr.) | Mixto $\hat\beta$ ($p_{\text{Holm}}$) | $I^2$ | Signo runs | $p_{\text{adj}}$ ruido (Holm) |
|---|---|---|---|---|---|---|---|---|
| `B3a − B3b` | **−0.0325** [−0.049, −0.016] | −0.17 | **5.4e-4** | 5.7e-4 | −0.0325 (3.0e-4) | 56% | 1+/3− | **0.0028** |
| `B3c − B3b` | +0.0012 [−0.017, 0.019] | 0.01 | 1.00 | 1.00 | +0.0012 (1.00) | 0% | 1+/3− | 1.00 |
| `B3f − B3b` | **−0.0368** [−0.055, −0.019] | −0.18 | **2.8e-4** | 4.1e-5 | −0.0368 (4.1e-5) | 0% | 0+/4− | **0.0014** |
| `B3g − B3b` (A/A) | +0.0022 [−0.010, 0.015] | 0.02 | 1.00 | 1.00 | +0.0022 (1.00) | 48% | 2+/2− | 1.00 |

**$\text{CLAP}_{\text{cross}}$**

| Contraste | $\bar{d}$ [IC 95%] | $d_z$ | $p_{\text{Holm}}$ ($t$) | $p_{\text{Holm}}$ (Wilcoxon estr.) | Mixto $\hat\beta$ ($p_{\text{Holm}}$) | TOST $\pm0.01$ ($p$) | Signo runs | $p_{\text{adj}}$ ruido (Holm) |
|---|---|---|---|---|---|---|---|---|
| `B3a − B3b` | +0.0020 [−0.005, 0.009] | 0.03 | 1.00 | 1.00 | +0.0020 (1.00) | **0.012** ✔ | 3+/1− | 1.00 |
| `B3c − B3b` | −0.0061 [−0.013, 0.0006] | −0.08 | 0.255 | 0.259 | −0.0061 (0.238) | 0.128 ✘ | 0+/4− | 0.76 |
| `B3f − B3b` | +0.0014 [−0.006, 0.008] | 0.02 | 1.00 | 1.00 | +0.0014 (1.00) | **0.0086** ✔ | 2+/2− | 1.00 |
| `B3g − B3b` (A/A) | −0.0069 [−0.014, 0.0004] | −0.08 | 0.255 | 0.259 | −0.0069 (0.189) | 0.204 ✘ | 2+/2− | 0.76 |

### 5.4 Diversidad y estructura NLP

| Métrica de corpus (media 4 runs) | B3a | B3b = B3g | B3c | B3f | Friedman $p$ (bloque = run) |
|---|---|---|---|---|---|
| MATTR-15 | 0.965 | 0.966 | 0.968 | **0.970** | 0.003 |
| Distinct-2 ↑ | 0.399 | 0.398 | 0.419 | **0.425** | 0.009 |
| Self-BLEU-4 ↓ | 0.520 | 0.520 | 0.506 | **0.501** | 0.009 |
| Dist. coseno inter-prompt ↑ | 0.260 | 0.252 | 0.252 | **0.262** | 0.012 |
| Densidad vocab. musical | 0.198 | **0.202** | 0.191 | 0.195 | 0.003 |
| Cos(raw, rep) | 0.210 | 0.208 | 0.212 | **0.218** | 0.035 |
| Longitud del reprompt (palabras) | 88.2 | 87.4 | 87.6 | **94.2** | 0.027 |

| Contraste por fila vs `B3b` | `musical_vocab_density` | `semantic_sim_raw_rep` | `distinctiveness_cos_dist` | `word_count_reprompt` |
|---|---|---|---|---|
| `B3a` | −0.0039 (p=0.036) | +0.0013 (n.s.) | **+0.0082** ($p_{\text{Holm}} = 10^{-6}$) | +0.8 (n.s.) |
| `B3c` | **−0.0109** ($p_{\text{Holm}} = 4\times10^{-8}$) | +0.0039 (n.s.) | +0.0009 (n.s.) | +0.2 (n.s.) |
| `B3f` | **−0.0070** ($p_{\text{Holm}} = 3\times10^{-4}$) | **+0.0100** ($p_{\text{Holm}} = 3\times10^{-7}$) | **+0.0107** ($p_{\text{Holm}} = 4\times10^{-11}$) | **+6.8** ($p_{\text{Holm}} = 3\times10^{-13}$) |

### 5.5 Desglose por `taste` (contrastes en $\text{CLAP}_{\text{rep}}$ vs `B3b`, $n = 120$ por celda)

| Taste | `B3a − B3b` | `B3c − B3b` | `B3f − B3b` | `B3g − B3b` |
|---|---|---|---|---|
| bitter | −0.026 (0.11) | −0.006 (0.76) | −0.029 (0.20) | +0.006 (0.66) |
| salty | **−0.045 (0.018)** | −0.005 (0.79) | **−0.058 (0.001)** | −0.018 (0.12) |
| sour | −0.003 (0.88) | +0.007 (0.65) | −0.009 (0.62) | +0.009 (0.46) |
| sweet | **−0.056 (0.002)** | +0.008 (0.66) | **−0.052 (0.001)** | +0.011 (0.38) |

Ganancia `rep − raw` en `sweet`: `B3a` = +0.003 ($p = 0.84$) y `B3f` = +0.008 ($p = 0.63$) **no mejoran el baseline**, mientras que `B3b` (+0.060), `B3c` (+0.068) y `B3g` (+0.071) sí ($p < 0.001$).

---

### 5.6 H-B3.0 — Piso de ruido intra-run (control A/A)

- **Hipótesis**: $H_0$: $\mu_{\text{B3g}} = \mu_{\text{B3b}}$ (réplica idéntica). Se espera **no** rechazar $H_0$, y $\lvert \text{B3b} - \text{B3g} \rvert$ define el piso de ruido.
- **Estadísticas**: `rep` $\Delta = +0.0022$ ($p_{\text{Holm}} = 1.0$); `cross` $\Delta = -0.0069$ ($p_{\text{Holm}} = 0.26$; sin corregir $p = 0.064$, mixto $p = 0.047$). Por run, $\lvert\Delta\rvert$ hasta 0.0186 (`cross`) y 0.0263 (`rep`); heterogeneidad $I^2 \approx 50\%$.
- **Resultado**: no se rechaza $H_0$ tras Holm. **Piso de ruido operacional**: $\hat\tau_{\text{batch}} = 0.0075$ (`cross`) y $0.0094$ (`rep`).
- **Observaciones**:
  - Como el reprompt de `B3g` sale del caché, el A/A **subestima** el ruido total del pipeline (no incluye la variabilidad del LLM). El piso real es igual o mayor que este.
  - En `cross`, el A/A queda casi en el límite de la significancia nominal. Una prueba por ítem sin ajuste de batch **sobre-detecta** efectos de magnitud ≈0.007.

### 5.7 H-B3.1 — El prompt creativo degrada la alineación (`B3c` vs `B3b`)

- **Hipótesis**: $H_0$: $\Delta_{\text{cross}}(\text{B3c} - \text{B3b}) = 0$; $H_1$: $\Delta_{\text{cross}} < 0$. Criterio: confirmar si $\Delta < 0$ con $p_{\text{Holm}} < 0.05$ en $N = 480$.
- **Estadísticas**: $\Delta_{\text{cross}} = -0.0061$ [−0.0128, 0.0006], $d_z = -0.08$, $p_{\text{Holm}} = 0.255$, mixto $p_{\text{Holm}} = 0.238$, ajustado por ruido $p_{\text{adj}} = 0.23$ (Holm 0.76). Signo negativo en 4/4 runs (prueba de signos $p = 0.125$), pero sólo un run es significativo por separado (s44, $p = 0.032$). TOST $p = 0.128$. En `rep`: $\Delta = +0.0012$ ($p = 0.90$).
- **Resultado**: **No se confirma $H_1$.** La caída sugerida en teamrun_001 ($-0.0152$) se reduce a menos de la mitad y es **de la misma magnitud que el A/A** ($-0.0069$). Tampoco se demuestra equivalencia: el resultado es **inconcluso con tendencia negativa leve**.
- **Observaciones**:
  - `B3c` es la única manipulación que **no** cambia la fidelidad audio↔reprompt ($\Delta_{\text{rep}} \approx 0$), pero aumenta la diversidad (Distinct-2 +0.021, Self-BLEU −0.013) y **reduce el vocabulario musical** (−1.1 pp, $d_z = -0.26$).
  - Con $d_z \approx 0.08$, 80% de potencia con $\alpha_{\text{Holm}} = 0.0125$ requeriría $N \approx \left(\frac{z_{1-\alpha/2} + z_{0.8}}{d_z}\right)^2 = \left(\frac{2.50 + 0.84}{0.08}\right)^2 \approx 1\,700$ observaciones pareadas, y aun así el efecto quedaría por debajo del piso de ruido de batch. **No tiene relevancia práctica seguir investigándolo.**

### 5.8 H-B3.2 — El prompt determinista no aporta ventaja (`B3a` vs `B3b`)

- **Hipótesis**: (i) $\Delta_{\text{cross}}(\text{B3a} - \text{B3b}) \approx 0$; (ii) $\Delta_{\text{rep}} < 0$.
- **Estadísticas**:
  - `cross`: $\Delta = +0.0020$ [−0.0050, 0.0090], $p_{\text{Holm}} = 1.0$; **TOST $p = 0.012$** (IC 90% [−0.0039, 0.0078] ⊂ ±0.01) → **equivalente**.
  - `rep`: $\Delta = -0.0325$ [−0.0493, −0.0156], $d_z = -0.17$, $p_{\text{Holm}} = 5.4\times10^{-4}$, mixto $p_{\text{Holm}} = 3.0\times10^{-4}$, $p_{\text{adj}}$ (Holm) $= 0.0028$. Heterogeneidad moderada ($I^2 = 56\%$): s42 −0.057, s43 −0.032, s44 −0.041, s45 +0.0005. Efecto aleatorio DL: $-0.031$ [−0.056, −0.006], $p = 0.016$.
- **Resultado**: **Se confirman (i) y (ii).** Pedir explícitamente “determinismo y conservadurismo” no mejora la alineación con el prompt del usuario y **reduce la fidelidad audio↔reprompt en ~15% relativo**.
- **Observaciones**: la penalización se concentra en `sweet` (−0.056) y `salty` (−0.045). En `sweet`, B3a deja de mejorar sobre el baseline. Los reprompts deterministas son algo más distintivos por fila (+0.008 en distancia coseno), pero eso no se traduce en mejor audio.

### 5.9 H-B3.3 — Desactivar el CoT es equivalente (`B3f` vs `B3b`)

- **Hipótesis** (criterio 4 de teamrun_001, §4.3): $H_0$: $\lvert\Delta_{\text{cross}}\rvert \ge 0.01$ vs $H_1$: $\lvert\Delta_{\text{cross}}\rvert < 0.01$ (TOST). Si se cumple, se puede adoptar `reasoning_effort=none` cuando se busque reducir latencia y costo sin perder alineación con el prompt del usuario, evaluando en paralelo su impacto bajo la Regla Conjunta `a + b` (§2).
- **Estadísticas**:
  - `cross`: $\Delta = +0.0014$, **IC 90% [−0.0045, 0.0073]**, **$p_{\text{TOST}} = 0.0086$** → equivalencia demostrada en **todas** las especificaciones (modelo mixto $p_{\text{TOST}} = 0.0067$; prompts únicos $N=244$: $\Delta = -0.0020$, IC 90% [−0.0088, +0.0048], $p_{\text{TOST}} = 0.0269$; ajustado por ruido de batch $p_{\text{TOST, adj}} = 0.0485$). Meta-análisis $I^2 = 0\%$.
  - `rep`: $\Delta = -0.0368$ [−0.0548, −0.0189], $d_z = -0.18$, $p_{\text{Holm}} = 2.8\times10^{-4}$ ($2.1\times10^{-4}$ con $m=3$), Wilcoxon estratificado $p_{\text{Holm}} = 4.1\times10^{-5}$, prompts únicos $N=244$ $\Delta = -0.0427$ ($p_{\text{Holm}} = 0.0015$), $p_{\text{adj}}$ (Holm) $= 0.0014$. **Negativo en 4/4 runs** (−0.038, −0.040, −0.039, −0.031) con $I^2 = 0\%$: es el efecto más reproducible de B3.
- **Resultado**: **Se confirma formalmente la condición de equivalencia de §4.3.4 en `_cross.csv`**, al tiempo que se confirma que la caída en $\text{CLAP}_{\text{rep}}$ observada como tendencia en teamrun_001 ($-0.0384, p_{\text{Holm}}=0.075$) es un **efecto real y altamente significativo** ($-0.0368$, −17% relativo; sólo 38.8% de prompts mejoran frente a `B3b`). Por tanto:
  - Si la prioridad operativa es **calidad musical / Regla Conjunta `a + b` (§2)**, se mantiene **`B3b`**.
  - Si la prioridad operativa es **latencia y costo de tokens (§4.3.4)**, **`B3f` (`reasoning_effort=none`) queda validada** como opción de bajo costo sin pérdida en `_cross`.
- **Observaciones**:
  - Sin CoT, el modelo escribe reprompts **más largos** (+6.8 palabras, 94 vs 87), más diversos (Distinct-2 0.425, la más alta) y **más cercanos semánticamente al prompt original** (+0.010), pero con menos vocabulario musical. Es decir, “parafrasea” más la escena y “traduce” menos a música, y MusicGen sigue peor esas instrucciones.
  - El ahorro esperado de `none` está en los **tokens de razonamiento** (ocultos), no en los de salida (que aumentan ~8%). La latencia y el costo **no se registraron** en estos runs, así que el beneficio económico no está cuantificado.
  - Igual que B3a, la penalización se concentra en `sweet` (−0.052) y `salty` (−0.058).

### 5.10 Resultado global B3

Integrando los **4 criterios de §4.3** y la **Regla de Decisión Conjunta `a + b` (§2)**:

| Variante | `cross` vs B3b (§4.3) | `rep` vs B3b (§2 `a + b`) | Diversidad NLP | Decisión |
|---|---|---|---|---|
| `B3b` (default) | — | — | Referencia (mayor vocab. musical: 20.2%) | **Mantener como default en producción** |
| `B3c` (creativo) | −0.006 (n.s., ≈ ruido A/A) | ≈ 0 (+0.001) | ↑ Distinct-2, ↓ Self-BLEU, ↓ vocab. musical | Hipótesis de degradación no confirmada; sin ventaja sobre `B3b` |
| `B3a` (determinista) | Equivalente (TOST $p=0.012$) | **−0.032** ($p_{\text{Holm}}<0.001$) | ≈ | **Descartar** |
| `B3f` (effort none) | **Equivalente** (TOST $p=0.0086$) | **−0.037** ($p_{\text{Holm}}<0.001$, 4/4 runs) | ↑ Distinct-2, +6.8 palabras, ↓ vocab. musical | **No usar como default** bajo `a + b`; **viable en modo baja latencia/costo** (§4.3.4) |

---

## 6. Comparación con teamrun_001

| Contraste | Métrica | teamrun_001 (1 run, seed 42) | teamrun_002 (4 runs agrupados) | Lectura |
|---|---|---|---|---|
| `B2b − B2a` | cross | −0.0116 ($p = 0.101$) | **+0.0090** ($p_{\text{mixto}} = 0.0092$; $p_{\text{adj}} = 0.078$) | **Inversión de signo**: el efecto de un run estaba dominado por ruido |
| `B2b − B2a` | rep | +0.0382 ($p = 0.038$) | **+0.0314** ($p_{\text{adj}} < 0.001$) | **Replicado** y robusto |
| `B3c − B3b` | cross | −0.0152 ($p = 0.032$, $p_{\text{Holm}} = 0.161$) | −0.0061 ($p_{\text{Holm}} = 0.255$) | Regresión a la media; no confirmado |
| `B3a − B3b` | cross | −0.0019 ($p = 0.81$) | +0.0020 (TOST $p = 0.012$) | **Nulo / equivalencia confirmada** |
| `B3a − B3b` | rep | −0.0515 ($p_{\text{Holm}} = 0.021$) | −0.0325 ($p_{\text{Holm}} < 0.001$) | **Replicado** (magnitud menor) |
| `B3f − B3b` | cross | −0.0018 ($p = 0.80$) | +0.0014 (TOST $p = 0.0086$) | **Equivalencia confirmada** |
| `B3f − B3b` | rep | −0.0384 ($p_{\text{Holm}} = 0.075$) | −0.0368 ($p_{\text{Holm}} < 0.001$) | **Replicado** y ahora altamente significativo |

> [!TIP]
> Los efectos sobre $\text{CLAP}_{\text{rep}}$ de magnitud ≥0.03 replican entre teamruns. Los efectos sobre $\text{CLAP}_{\text{cross}}$ de magnitud ≤0.015 no replican o cambian de signo, lo que confirma la predicción de teamrun_001 (§2) sobre la baja sensibilidad de esa métrica.

---

## 7. Observaciones sobre la validez de las métricas

1. **`cross` refleja sobre todo el prompt, no el reprompt.** Correlación de Spearman por fila:

   | | B2 | B3 |
   |---|---|---|
   | $\rho(\text{raw}, \text{cross})$ | 0.64 | 0.62 |
   | $\rho(\text{rep}, \text{cross})$ | 0.06 | 0.08 |

   El valor de `cross` depende del texto narrativo del usuario (el mismo en `raw` y `cross`) y casi nada de la calidad del reprompt.

2. **Componentes de varianza del modelo mixto** (correlación intraclase del prompt):

   $$
   \text{ICC}_{\text{prompt}} = \frac{\sigma^2_{\text{prompt}}}{\sigma^2_{\text{prompt}} + \sigma^2_{\text{run}} + \sigma^2}
   $$

   | | $\sigma^2_{\text{prompt}}$ | $\sigma^2_{\text{run}}$ | $\sigma^2$ residual | ICC prompt |
   |---|---|---|---|---|
   | B2 `rep` | 0.0104 | ≈0 | 0.0131 | 0.44 |
   | B2 `cross` | 0.0068 | ≈0 | 0.0029 | **0.70** |
   | B3 `rep` | 0.0093 | ≈0 | 0.0167 | 0.36 |
   | B3 `cross` | 0.0068 | ≈0 | 0.0029 | **0.70** |

   El efecto de run (semilla) es **despreciable**: las diferencias entre runs vienen de qué prompts se muestrean, no de deriva del pipeline.

3. **Todas las variantes quedan por debajo del baseline en `cross`** (−0.012 a −0.022, $p \le 0.005$). Esto es esperable: el audio baseline se genera con el mismo texto que luego lo evalúa (comparación circular). No indica que el reprompt empeore la experiencia del usuario.

4. **Correlación ordinal Kendall $\tau$ por `taste` (`raw` vs `rep`)**: en los 8 reportes individuales (`hallazgos_*.md` §4), $\tau$ permanece débil en casi todas las celdas ($\lvert\tau\rvert \le 0.33$, mediana $\approx 0.08$), confirmando que el reprompt reordena sustancialmente el acoplamiento texto→audio en lugar de aplicar un desplazamiento constante al score del prompt crudo.

5. **`rep` sí discrimina configuraciones**, con efectos reproducibles de 0.03–0.04 entre runs y teamruns.

---

## 8. Limitaciones

- **Caché LLM compartido en A/A y repeticiones entre semillas *(sin impacto decisorio)***: `B3g` mide únicamente el ruido de audio ($\sigma^2_{\text{MusicGen}}$) y los 166 prompts repetidos entre semillas reutilizan el texto de su variante. No obstante, ya se evaluaron **244 prompts únicos** (94% del dataset) con llamadas LLM independientes entre variantes, el análisis sobre $N=244$ confirma todas las inferencias y añadir $\sigma^2_{\text{LLM}}$ al control A/A sólo subiría el piso de ruido sin alterar ningún ganador ([ver explicación detallada](Nota_Impacto_Cache_LLM_teamrun_002.md)).
- **Reutilización de prompts** entre semillas (244 únicos para 480 observaciones por variante). Se controla tanto con el efecto aleatorio de prompt como con la tabla de sensibilidad $N=244$.
- **Ruido de batch con 8 réplicas**: $\hat\tau_{\text{batch}}$ se estima con $R = 8$ diferencias por run, así que es una estimación con incertidumbre propia.
- **Latencia, costo y tokens de razonamiento no se registraron**, lo que impide cuantificar el beneficio de `B3f` o el costo de `B2b`.
- **Un solo evaluador (LAION-CLAP)**, sin validación perceptual humana.
- El baseline `raw` es común a todas las variantes, así que las ganancias vs baseline comparten su error.

---

## 9. Recomendaciones

1. **B2 — Preferir `B2b` (sin filtro) bajo la Regla Conjunta `a + b` (§2)** como candidata de producción: mejora robusta en $\text{CLAP}_{\text{rep}}$ (+0.031, 4/4 runs), mayor ganancia sobre `raw`, mayor diversidad inter-prompt y sin degradación de $\text{CLAP}_{\text{cross}}$ (+0.009). Mantener `B2a` sólo si, tras medir tokens de entrada, el sobrecosto de incluir todas las dimensiones resulta prohibitivo (§3).
2. **B3 — Mantener `B3b` (default) como configuración principal**. Descartar `B3a`. Bajo la Regla Conjunta `a + b` no conviene usar `B3f` por defecto (pierde ~17% en $\text{CLAP}_{\text{rep}}$ en 4/4 runs), pero **sí queda validada bajo el criterio de equivalencia §4.3.4** ($\lvert\Delta_{\text{cross}}\rvert < 0.01$, TOST $p = 0.0086$) para perfiles donde la latencia o el costo de tokens de razonamiento sean prioritarios. `B3c` no degrada de forma demostrable, pero tampoco supera a `B3b`.
3. **Higiene de caché para futuros experimentos *(no requiere re-ejecutar `teamrun_002`)***: las conclusiones actuales de B2 y B3 son definitivas ([Nota_Impacto_Cache_LLM_teamrun_002.md](Nota_Impacto_Cache_LLM_teamrun_002.md)). Únicamente como mejora de código para futuras ablaciones que usen controles A/A, añadir `.cache/` a `.dvcignore` e incluir un `cache_salt` en la variante réplica para capturar también $\sigma^2_{\text{LLM}}$.
4. **Adoptar el ajuste por ruido de batch** (§2.6) en `models/ablation_analysis.py` y reportar $p_{\text{adj}}$ junto a $p_{\text{Holm}}$. Para `cross`, no interpretar diferencias agrupadas con $\lvert\Delta\rvert < 0.01$.
5. **Registrar latencia y tokens** (entrada, salida y razonamiento) por variante, para cerrar las decisiones costo-beneficio de `B2b` y `B3f`.
6. **No ejecutar más runs de B2/B3 para `cross`**: la potencia necesaria ($N > 1\,500$) no se justifica para efectos por debajo del piso de ruido. Si se hacen más ablaciones, priorizar $\text{CLAP}_{\text{rep}}$ y una evaluación perceptual humana en una submuestra.

---

## Anexo A. Runs incluidos

| Ablación | Run ID | Seed | Variantes | Sample hash |
|---|---|---|---|---|
| B2 | `R20261119_193015` | 42 | B2a, B2b | `7f7f1564…` |
| B2 | `R20261120_015035` | 43 | B2a, B2b | `ea9c4de3…` |
| B2 | `R20261120_133827` | 44 | B2a, B2b | `76ac9e5a…` |
| B2 | `R20261120_174707` | 45 | B2a, B2b | `886f4a28…` |
| B3 | `R20261120_202228` | 42 | B3a, B3b, B3c, B3f, B3g | `7f7f1564…` |
| B3 | `R20261121_023949` | 43 | B3a, B3b, B3c, B3f, B3g | `ea9c4de3…` |
| B3 | `R20261121_091142` | 44 | B3a, B3b, B3c, B3f, B3g | `76ac9e5a…` |
| B3 | `R20261123_015439` | 45 | B3a, B3b, B3c, B3f, B3g | `886f4a28…` |

Reportes por run: `hallazgos_B2_R*.md` y `hallazgos_B3_R*.md` en este directorio; artefactos completos en `data/ablations/analysis/<B2|B3|nlp>_<RUN>/`.

## Anexo B. Archivos generados

| Archivo | Contenido |
|---|---|
| [Nota_Impacto_Cache_LLM_teamrun_002.md](Nota_Impacto_Cache_LLM_teamrun_002.md) | Nota de soporte sobre por qué el caché LLM no afecta las conclusiones ni requiere re-ejecuciones |
| [scripts/aggregate_teamrun_002.py](scripts/aggregate_teamrun_002.py) | Script reproducible del análisis agregado |
| [agg_outputs/agg_summary.json](agg_outputs/agg_summary.json) | Diseño, componentes de varianza, omnibus, piso de ruido |
| `agg_outputs/{B2,B3}_pooled_long.csv` | Datos largos por run × variante × prompt |
| `agg_outputs/{B2,B3}_descriptives_{pooled,by_run}.csv` | Medias por variante |
| `agg_outputs/{B2,B3}_gain_vs_baseline.csv` | Ganancia `rep − raw` y `cross − raw` |
| `agg_outputs/{B2,B3}_contrasts_{pooled,by_run}.csv` | Contrastes CLAP y NLP con Holm ($m=4$ y $m=3$ en B3) |
| `agg_outputs/{B2,B3}_unique_prompts_sensitivity.csv` | Contrastes y TOST colapsados a los $N=244$ prompts únicos |
| `agg_outputs/{B2,B3}_meta_analysis.csv` | Meta-análisis EF/EA, $Q$, $I^2$ |
| `agg_outputs/{B2,B3}_mixed_model.csv` | Coeficientes del modelo mixto |
| `agg_outputs/{B2,B3}_tost.csv` | Pruebas de equivalencia |
| `agg_outputs/{B2,B3}_taste_{breakdown,contrasts}.csv` | Desglose por sabor |
| `agg_outputs/{B2,B3}_nlp_corpus_{by_run,pooled}.csv` | Métricas NLP de corpus |
| `agg_outputs/{B2,B3}_reprompt_text_identity.csv`, `B2a_vs_B3b_crosscheck.csv` | Evidencia de caché/identidad textual |
| `agg_outputs/B3_aa_noise.csv`, `aa_noise_floor_by_run.csv`, `contrasts_noise_adjusted.csv` | Piso de ruido y contrastes ajustados |
