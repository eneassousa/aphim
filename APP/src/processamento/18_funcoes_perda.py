"""
Módulo 18 — Comparação de Funções de Perda na Validação (Fase 3a) (Projeto APHIM)
Dissertação de Mestrado: Priorização Espacial Mensal para Ação contra Queimadas no Pará.

Objetivos:
- Parte A: Medir dispersão e excesso de zeros do alvo y (somente treino, alvos até 2023-12)
  em 5 recortes: município-mês, grades de 10 km, 5 km e 2,5 km (todas as células) e grade 5 km
  nos 15 municípios do topo de cada mês.
- Parte B: Comparar 5 funções de perda no Nível 1 (município) na validação (dobras 2022 e 2023)
  com os 20 atributos do D0 e grade de 8 combinações de hiperparâmetros.
- Parte C: Comparar as mesmas 5 funções de perda no Nível 2 (grade 5 km) na validação
  (dobras 2022 e 2023) com os 27 atributos do G2 e grade de 16 combinações de hiperparâmetros.
- Parte D: Salvar CSVs e resumo em data/processed_perda/resultados/.

Regras estritas:
- Não alterar nenhum arquivo em data/processed*/.
- Não tocar no conjunto de teste (2024-2025) nem em 2026.
- Semente 42 em tudo.
- Regra de troca: uma perda só substitui a Poisson se ganhar >= +0,5 ponto na média de validação.
"""

import os
import sys
import json
import time
import gc
from pathlib import Path
from typing import Dict, List, Tuple, Any

import numpy as np
import pandas as pd
import geopandas as gpd
import xgboost as xgb

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from src.utils.logger import setup_logger
from src.utils.metricas_priorizacao import calcular_metricas_mes

logger = setup_logger("processamento_18_funcoes_perda")

# =============================================================================
# CONSTANTES E ATRIBUTOS (idênticos aos scripts 09, 14, 15 e 17)
# =============================================================================

# Ordem canônica dos 20 atributos de D0 (garante reprodutibilidade com colsample_bytree=0.8)
FEATURES_D0_CANONICA = [
    "focos_t", "focos_t1", "focos_t2", "focos_media_hist_mes",
    "anom_prec_mm", "anom_t2m_media_c", "anom_umid_solo", "prec_3m", "anom_prec_3m",
    "prec_6m", "anom_prec_6m", "meses_secos_seguidos", "umid_solo_t1", "anom_umid_solo_3m",
    "razao_fogo_t", "variacao_anual_t",
    "focos_vizinhos_t", "razao_fogo_vizinhos_t",
    "mes_sin", "mes_cos"
]

PARAMS_D0 = {
    "n_estimators": 300,
    "learning_rate": 0.03,
    "max_depth": 5,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 1
}

FEATURES_CELULA_BASE = [
    "focos_t",
    "focos_t1",
    "focos_t2",
    "focos_mm3",
    "focos_mesmo_mes_ano_ant",
    "focos_media_hist_mes",
    "focos_vizinhos_t",
    "focos_vizinhos_media_hist_mes",
    "mes_sin",
    "mes_cos",
    "focos_mun_t",
    "prec_mm",
    "ur_pct",
    "dpv_kpa",
    "umid_solo",
    "anom_prec_mm"
]

FEATURES_CELULA_DETER = [
    "deter_desmat_cel_3m",
    "deter_desmat_cel_12m",
    "deter_degrad_cel_3m",
    "deter_degrad_cel_12m",
    "deter_desmat_viz_12m"
]

FEATURES_RECORRENCIA_BASE = [
    "meses_desde_ultimo_foco",
    "anos_com_fogo_3a",
    "frac_meses_fogo_24m",
    "focos_janela_retorno",
    "frac_meses_fogo_24m_viz"
]

FEATURES_G2 = FEATURES_CELULA_BASE + FEATURES_CELULA_DETER + FEATURES_RECORRENCIA_BASE + ["taxa_retorno_emp"]

PARAMS_G2 = {
    "max_depth": 6,
    "learning_rate": 0.05,
    "n_estimators": 600,
    "min_child_weight": 10
}

PERDAS_CONFIG = [
    {"nome": "poisson", "tipo": "regressor", "objective": "count:poisson", "extra": {}},
    {"nome": "tweedie_1.2", "tipo": "regressor", "objective": "reg:tweedie", "extra": {"tweedie_variance_power": 1.2}},
    {"nome": "tweedie_1.5", "tipo": "regressor", "objective": "reg:tweedie", "extra": {"tweedie_variance_power": 1.5}},
    {"nome": "rank_pairwise", "tipo": "ranker", "objective": "rank:pairwise", "extra": {}},
    {"nome": "rank_ndcg", "tipo": "ranker", "objective": "rank:ndcg", "extra": {"ndcg_exp_gain": False}},
]

REF_D0_MEDIA = 56.409286  # 56,4% (2022 = 58,53%, 2023 = 54,29%)
REF_G2_MEDIA = 53.195851  # 53,2% (2022 = 52,38%, 2023 = 54,01%)
LIMIAR_VITORIA_PP = 0.5   # +0,5 ponto percentual
LIMITE_RANKERS_GRADE_S = 3 * 3600  # 3 horas


def fmt_br(x: float, casas: int = 2) -> str:
    """Formata número no padrão brasileiro (ponto de milhar, vírgula decimal)."""
    if casas == 0:
        return f"{x:,.0f}".replace(",", ".")
    return f"{x:,.{casas}f}".replace(",", "X").replace(".", ",").replace("X", ".")


# =============================================================================
# FUNÇÕES DE MÉTRICAS (idênticas ao script 14 e metricas_priorizacao.py)
# =============================================================================

def avaliar_predicoes_val_municipio(df_val: pd.DataFrame, preds: np.ndarray) -> float:
    """Calcula a Captura@15 média mensal no conjunto de validação (retorna fração 0-1)."""
    df_eval = df_val[["cd_mun", "mes_alvo", "y", "pct_floresta"]].copy()
    df_eval["pred"] = preds
    caps = []
    for mes in sorted(df_eval["mes_alvo"].unique()):
        sub = df_eval[df_eval["mes_alvo"] == mes]
        met, _ = calcular_metricas_mes(sub, col_score="pred", k_valores=(15,))
        caps.append(met["captura_15"])
    return float(np.mean(caps))


def get_top15_obs_emissao(df_subset: pd.DataFrame) -> Dict[str, List[str]]:
    """Identifica os 15 municípios com mais focos observados em t para cada mês (igual script 14)."""
    top15_dict = {}
    for m_alvo, grp in df_subset.groupby("mes_alvo"):
        mun_focos_t = grp.groupby("cd_mun")["focos_mun_t"].first()
        top15_muns = mun_focos_t.sort_values(ascending=False).head(15).index.tolist()
        top15_dict[m_alvo] = top15_muns
    return top15_dict


def calcular_captura_area_mes(
    df_mes: pd.DataFrame,
    col_score: str,
    top15_muns: List[str],
    pct_area_k: float = 10.0
) -> float:
    """Calcula a CapturaÁrea@k% para um único mês dentro dos 15 municípios (igual script 14)."""
    sub_top15 = df_mes[df_mes["cd_mun"].isin(top15_muns)]
    focos_capturados = 0.0
    focos_top15 = 0.0

    for _, grp in sub_top15.groupby("cd_mun"):
        f_mun = grp["y"].sum()
        focos_top15 += f_mun

        grp_sort = grp.sort_values(by=[col_score, "cell_id"], ascending=[False, True])
        cell_areas = grp_sort["area_km2"].values
        cum_areas = np.cumsum(cell_areas)
        total_mun_area = cum_areas[-1] if len(cum_areas) > 0 else 0.0
        target_area = (pct_area_k / 100.0) * total_mun_area

        mask = (cum_areas - cell_areas) < target_area
        focos_capturados += grp_sort.iloc[mask]["y"].sum()

    cap = (focos_capturados / focos_top15) if focos_top15 > 0 else 0.0
    return float(cap)


def avaliar_predicoes_val_grade(
    df_val: pd.DataFrame,
    preds: np.ndarray,
    top15_val: Dict[str, List[str]]
) -> float:
    """Calcula a CapturaÁrea@10% média mensal na validação da grade (retorna fração 0-1)."""
    df_v = df_val[["cell_id", "cd_mun", "mes_alvo", "y", "area_km2"]].copy()
    df_v["pred"] = preds
    scores = [
        calcular_captura_area_mes(df_v[df_v["mes_alvo"] == m], "pred", top15_val[m], pct_area_k=10.0)
        for m in sorted(df_v["mes_alvo"].unique())
    ]
    return float(np.mean(scores))


# =============================================================================
# PARTE A: DISPERSÃO DO ALVO (SÓ TREINO, ALVOS ATÉ 2023-12)
# =============================================================================

def calcular_estatisticas_y(nome_base: str, y: np.ndarray) -> Dict[str, Any]:
    """Calcula estatísticas de dispersão e excesso de zeros do vetor alvo y."""
    y_f = np.asarray(y, dtype=np.float64)
    n = int(len(y_f))
    prop_zeros = float(np.mean(y_f == 0))
    media = float(np.mean(y_f))
    variancia = float(np.var(y_f, ddof=1))
    razao_var_media = float(variancia / media) if media > 0 else np.nan
    p50, p90, p99 = [float(v) for v in np.percentile(y_f, [50, 90, 99])]
    y_max = float(np.max(y_f))
    return {
        "base": nome_base,
        "n_linhas": n,
        "prop_zeros": prop_zeros,
        "media": media,
        "variancia": variancia,
        "razao_var_media": razao_var_media,
        "p50": p50,
        "p90": p90,
        "p99": p99,
        "max": y_max
    }


def executar_parte_a(processed_dir: Path, out_dir: Path) -> Tuple[pd.DataFrame, float]:
    """Executa a Parte A: dispersão do alvo nas 5 bases de treino (alvos <= 2023-12)."""
    t0 = time.time()
    logger.info("=== PARTE A: DISPERSÃO DO ALVO (TREINO, ALVOS ATÉ 2023-12) ===")
    registros = []

    # 1. Município-mês (treino)
    df_mun = pd.read_parquet(processed_dir / "aphim_modelagem_v2.parquet", columns=["conjunto", "mes_alvo", "y"])
    tr_mun = df_mun[(df_mun["conjunto"] == "treino") & (df_mun["mes_alvo"] <= "2023-12")]
    registros.append(calcular_estatisticas_y("Município-mês (treino)", tr_mun["y"].values))
    del df_mun, tr_mun
    gc.collect()

    # 2. Grade de 10 km (todas as células, treino)
    df_g10 = pd.read_parquet(processed_dir / "grade_10000m_modelagem.parquet", columns=["conjunto", "mes_alvo", "y"])
    tr_g10 = df_g10[(df_g10["conjunto"] == "treino") & (df_g10["mes_alvo"] <= "2023-12")]
    registros.append(calcular_estatisticas_y("Grade 10 km — todas as células (treino)", tr_g10["y"].values))
    del df_g10, tr_g10
    gc.collect()

    # 3. Grade de 5 km (todas as células, treino) e 5. Top 15 municípios de cada mês (treino)
    df_g5 = pd.read_parquet(
        processed_dir / "grade_5000m_modelagem.parquet",
        columns=["conjunto", "mes_alvo", "cd_mun", "focos_mun_t", "y"]
    )
    df_g5["cd_mun"] = df_g5["cd_mun"].astype(str).str.zfill(7)
    tr_g5 = df_g5[(df_g5["conjunto"] == "treino") & (df_g5["mes_alvo"] <= "2023-12")]
    registros.append(calcular_estatisticas_y("Grade 5 km — todas as células (treino)", tr_g5["y"].values))

    # Top 15 municípios com mais focos observados em t por mês (mesmo critério do script 14)
    top15_treino_g5 = get_top15_obs_emissao(tr_g5)
    mask_top15 = np.zeros(len(tr_g5), dtype=bool)
    mes_arr = tr_g5["mes_alvo"].values
    mun_arr = tr_g5["cd_mun"].values
    for m_alvo, muns_top in top15_treino_g5.items():
        mask_top15 |= (mes_arr == m_alvo) & np.isin(mun_arr, muns_top)
    y_g5_top15 = tr_g5["y"].values[mask_top15]
    del df_g5, tr_g5
    gc.collect()

    # 4. Grade de 2,5 km (todas as células, treino)
    df_g25 = pd.read_parquet(processed_dir / "grade_2500m_modelagem.parquet", columns=["conjunto", "mes_alvo", "y"])
    tr_g25 = df_g25[(df_g25["conjunto"] == "treino") & (df_g25["mes_alvo"] <= "2023-12")]
    registros.append(calcular_estatisticas_y("Grade 2,5 km — todas as células (treino)", tr_g25["y"].values))
    del df_g25, tr_g25
    gc.collect()

    # 5. Adicionar recorte Top 15 da grade de 5 km
    registros.append(calcular_estatisticas_y("Grade 5 km — top 15 municípios/mês (treino)", y_g5_top15))

    df_disp = pd.DataFrame(registros)
    out_csv = out_dir / "dispersao_alvo.csv"
    df_disp.to_csv(out_csv, index=False, encoding="utf-8")
    logger.info(f"Tabela dispersao_alvo.csv salva em '{out_csv}'.")

    print("\n" + "=" * 110)
    print("                   PARTE A — DISPERSÃO DO ALVO y (TREINO, ALVOS ATÉ 2023-12)")
    print("=" * 110)
    print(df_disp.to_string(index=False))
    print("=" * 110 + "\n")

    dt = time.time() - t0
    logger.info(f"Parte A concluída em {dt:.1f}s.")
    return df_disp, dt


# =============================================================================
# PARTE B: NÍVEL 1 (MUNICÍPIO), VALIDAÇÃO
# =============================================================================

def preparar_dados_ranker_municipio(df: pd.DataFrame) -> Tuple[pd.DataFrame, np.ndarray]:
    """Ordena o DataFrame por mes_emissao (qid) e retorna df ordenado e vetor qid inteiro."""
    df_ord = df.sort_values(by=["mes_emissao", "cd_mun"], ascending=[True, True]).reset_index(drop=True)
    qid, _ = pd.factorize(df_ord["mes_emissao"], sort=False)
    return df_ord, qid.astype(np.int32)


def ajustar_e_prever_municipio(
    cfg_perda: Dict[str, Any],
    params: Dict[str, Any],
    feats: List[str],
    df_tr: pd.DataFrame,
    df_val: pd.DataFrame,
    df_tr_rank: pd.DataFrame,
    qid_tr: np.ndarray
) -> np.ndarray:
    """Treina modelo (regressor ou ranker) no Nível 1 e retorna predições na validação."""
    common_kwargs = {
        "n_estimators": params["n_estimators"],
        "learning_rate": params["learning_rate"],
        "max_depth": params["max_depth"],
        "subsample": params["subsample"],
        "colsample_bytree": params["colsample_bytree"],
        "min_child_weight": params["min_child_weight"],
        "objective": cfg_perda["objective"],
        "random_state": 42,
        "n_jobs": -1,
        **cfg_perda["extra"]
    }

    if cfg_perda["tipo"] == "regressor":
        model = xgb.XGBRegressor(**common_kwargs)
        model.fit(df_tr[feats], df_tr["y"].values)
        return np.maximum(0.0, model.predict(df_val[feats]))
    else:
        model = xgb.XGBRanker(**common_kwargs)
        model.fit(df_tr_rank[feats], df_tr_rank["y"].astype(np.int32).values, qid=qid_tr)
        # Rankers produzem scores reais (podem ser negativos); não truncar em 0
        return model.predict(df_val[feats])


def executar_parte_b(processed_dir: Path, out_dir: Path) -> Tuple[pd.DataFrame, Dict[str, Any], float]:
    """Executa a Parte B: checagem obrigatória e comparação de 5 perdas no Nível 1 (município)."""
    t0 = time.time()
    logger.info("=== PARTE B: NÍVEL 1 (MUNICÍPIO), VALIDAÇÃO (DOBRAS 2022 E 2023) ===")

    df_mod = pd.read_parquet(processed_dir / "aphim_modelagem_v2.parquet")
    df_mod["cd_mun"] = df_mod["cd_mun"].astype(str).str.zfill(7)

    df_treino = df_mod[df_mod["conjunto"] == "treino"].copy()
    df_tr_22 = df_treino[(df_treino["mes_alvo"] >= "2020-02") & (df_treino["mes_alvo"] <= "2021-12")].copy()
    df_val_22 = df_treino[df_treino["mes_alvo"].str.startswith("2022-")].copy()
    df_tr_23 = df_treino[(df_treino["mes_alvo"] >= "2020-02") & (df_treino["mes_alvo"] <= "2022-12")].copy()
    df_val_23 = df_treino[df_treino["mes_alvo"].str.startswith("2023-")].copy()

    logger.info(f"Dobra 2022: treino={len(df_tr_22):,}, val={len(df_val_22):,} | Dobra 2023: treino={len(df_tr_23):,}, val={len(df_val_23):,}")

    # Dados ordenados por qid para rankers
    df_tr_22_rank, qid_22 = preparar_dados_ranker_municipio(df_tr_22)
    df_tr_23_rank, qid_23 = preparar_dados_ranker_municipio(df_tr_23)

    # -------------------------------------------------------------------------
    # CHECAGEM OBRIGATÓRIA: Poisson com PARAMS_D0 deve reproduzir 56,4 (±0,1)
    # -------------------------------------------------------------------------
    logger.info("Executando checagem obrigatória do Nível 1 (Poisson com PARAMS_D0)...")
    cfg_poisson = PERDAS_CONFIG[0]
    p22_ref = ajustar_e_prever_municipio(cfg_poisson, PARAMS_D0, FEATURES_D0_CANONICA, df_tr_22, df_val_22, df_tr_22_rank, qid_22)
    p23_ref = ajustar_e_prever_municipio(cfg_poisson, PARAMS_D0, FEATURES_D0_CANONICA, df_tr_23, df_val_23, df_tr_23_rank, qid_23)
    c22_ref = avaliar_predicoes_val_municipio(df_val_22, p22_ref) * 100.0
    c23_ref = avaliar_predicoes_val_municipio(df_val_23, p23_ref) * 100.0
    med_ref = (c22_ref + c23_ref) / 2.0
    diff_ref = abs(med_ref - REF_D0_MEDIA)

    logger.info(
        f"Checagem Nível 1 (PARAMS_D0): 2022={c22_ref:.4f}%, 2023={c23_ref:.4f}%, "
        f"Média={med_ref:.4f}% | Referência={REF_D0_MEDIA:.4f}% | |diff|={diff_ref:.4f} p.p."
    )
    if diff_ref > 0.10:
        msg = (
            f"FALHA NA CHECAGEM OBRIGATÓRIA DO NÍVEL 1: "
            f"2022={c22_ref:.4f}%, 2023={c23_ref:.4f}%, Média={med_ref:.4f}% "
            f"(esperado ~56,4%, |diff|={diff_ref:.4f} > 0,10 p.p.). PARANDO."
        )
        logger.error(msg)
        raise ValueError(msg)
    logger.info("CHECAGEM OBRIGATÓRIA DO NÍVEL 1 APROVADA!")

    # Grade de 8 combinações
    grade_mun = []
    for md in [3, 5]:
        for lr in [0.03, 0.1]:
            for ne in [300, 600]:
                grade_mun.append({
                    "max_depth": md,
                    "learning_rate": lr,
                    "n_estimators": ne,
                    "subsample": PARAMS_D0["subsample"],
                    "colsample_bytree": PARAMS_D0["colsample_bytree"],
                    "min_child_weight": PARAMS_D0["min_child_weight"],
                })
    assert len(grade_mun) == 8

    resultados_mun = []
    for cfg in PERDAS_CONFIG:
        t_p = time.time()
        melhor_med = -1.0
        melhor_22 = -1.0
        melhor_23 = -1.0
        melhor_params = None

        for p in grade_mun:
            pr22 = ajustar_e_prever_municipio(cfg, p, FEATURES_D0_CANONICA, df_tr_22, df_val_22, df_tr_22_rank, qid_22)
            pr23 = ajustar_e_prever_municipio(cfg, p, FEATURES_D0_CANONICA, df_tr_23, df_val_23, df_tr_23_rank, qid_23)
            s22 = avaliar_predicoes_val_municipio(df_val_22, pr22) * 100.0
            s23 = avaliar_predicoes_val_municipio(df_val_23, pr23) * 100.0
            s_med = (s22 + s23) / 2.0

            if s_med > melhor_med:
                melhor_med = s_med
                melhor_22 = s22
                melhor_23 = s23
                melhor_params = {
                    "max_depth": p["max_depth"],
                    "learning_rate": p["learning_rate"],
                    "n_estimators": p["n_estimators"]
                }

        logger.info(
            f"[Nível 1 | {cfg['nome']:13s}] 2022={melhor_22:.3f}% | 2023={melhor_23:.3f}% | "
            f"Média={melhor_med:.3f}% | Melhor={melhor_params} ({time.time() - t_p:.1f}s)"
        )
        resultados_mun.append({
            "perda": cfg["nome"],
            "melhor_combinacao": json.dumps(melhor_params, ensure_ascii=False),
            "dobra_2022": round(melhor_22, 4),
            "dobra_2023": round(melhor_23, 4),
            "media": round(melhor_med, 4),
        })

    df_res_mun = pd.DataFrame(resultados_mun)
    media_poisson_mun = float(df_res_mun.loc[df_res_mun["perda"] == "poisson", "media"].iloc[0])
    df_res_mun["diff_poisson"] = (df_res_mun["media"] - media_poisson_mun).round(4)

    out_csv = out_dir / "perdas_validacao_municipio.csv"
    df_res_mun.to_csv(out_csv, index=False, encoding="utf-8")
    logger.info(f"Tabela perdas_validacao_municipio.csv salva em '{out_csv}'.")

    print("\n" + "=" * 105)
    print("             PARTE B — VALIDAÇÃO NÍVEL 1 (MUNICÍPIO) — CAPTURA@15 (%)")
    print("=" * 105)
    print(df_res_mun.to_string(index=False))
    print("=" * 105 + "\n")

    # Regra de decisão Nível 1
    df_nao_poisson = df_res_mun[df_res_mun["perda"] != "poisson"]
    melhor_alt = df_nao_poisson.loc[df_nao_poisson["media"].idxmax()]
    if float(melhor_alt["diff_poisson"]) >= LIMIAR_VITORIA_PP:
        decisao_mun = (
            f"{melhor_alt['perda']} venceu por {fmt_br(float(melhor_alt['diff_poisson']), 2)} pontos; "
            f"teste não executado, aguardar decisão"
        )
        logger.warning(f"AVISO NÍVEL 1: {decisao_mun}")
    else:
        decisao_mun = "Poisson mantida"
        logger.info(f"DECISÃO NÍVEL 1: {decisao_mun} (melhor alternativa: {melhor_alt['perda']} com {melhor_alt['diff_poisson']:+.3f} p.p.).")

    dt = time.time() - t0
    logger.info(f"Parte B concluída em {dt:.1f}s.")
    info_b = {
        "checagem_2022": c22_ref,
        "checagem_2023": c23_ref,
        "checagem_media": med_ref,
        "decisao": decisao_mun
    }
    return df_res_mun, info_b, dt


# =============================================================================
# PARTE C: NÍVEL 2 (GRADE DE 5 KM), VALIDAÇÃO
# =============================================================================

def preparar_dados_ranker_grade(df: pd.DataFrame) -> Tuple[pd.DataFrame, np.ndarray]:
    """Ordena o DataFrame por (mes_emissao, cd_mun, cell_id) e cria qid = (mes_emissao, cd_mun)."""
    df_ord = df.sort_values(by=["mes_emissao", "cd_mun", "cell_id"], ascending=[True, True, True]).reset_index(drop=True)
    qid = df_ord.groupby(["mes_emissao", "cd_mun"], sort=False).ngroup().values.astype(np.int32)
    return df_ord, qid


def ajustar_e_prever_grade(
    cfg_perda: Dict[str, Any],
    params: Dict[str, Any],
    feats: List[str],
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    X_tr_rank: np.ndarray,
    y_tr_rank: np.ndarray,
    qid_tr: np.ndarray
) -> np.ndarray:
    """Treina modelo (regressor ou ranker) na grade de 5 km em GPU (com fallback CPU)."""
    base_kwargs = {
        "max_depth": params["max_depth"],
        "learning_rate": params["learning_rate"],
        "n_estimators": params["n_estimators"],
        "min_child_weight": params["min_child_weight"],
        "objective": cfg_perda["objective"],
        "tree_method": "hist",
        "random_state": 42,
        **cfg_perda["extra"]
    }

    for dev in ["cuda", "cpu"]:
        try:
            if cfg_perda["tipo"] == "regressor":
                model = xgb.XGBRegressor(**base_kwargs, device=dev)
                model.fit(X_tr, y_tr)
                if dev == "cuda":
                    model.set_params(device="cpu")
                return np.maximum(0.0, model.predict(X_val))
            else:
                model = xgb.XGBRanker(**base_kwargs, device=dev)
                model.fit(X_tr_rank, y_tr_rank, qid=qid_tr)
                if dev == "cuda":
                    model.set_params(device="cpu")
                return model.predict(X_val)
        except Exception as e:
            if dev == "cuda":
                logger.warning(f"Falha em CUDA para {cfg_perda['nome']} ({e}); tentando CPU...")
            else:
                raise


def executar_parte_c(
    processed_dir: Path,
    processed_deter_dir: Path,
    processed_rec_dir: Path,
    out_dir: Path
) -> Tuple[pd.DataFrame, Dict[str, Any], float]:
    """Executa a Parte C: checagem obrigatória e comparação de 5 perdas no Nível 2 (grade 5 km)."""
    t0 = time.time()
    logger.info("=== PARTE C: NÍVEL 2 (GRADE DE 5 KM), VALIDAÇÃO (DOBRAS 2022 E 2023) ===")

    logger.info("Carregando bases da grade de 5 km (base + DETER + recorrência)...")
    df_mod = pd.read_parquet(processed_dir / "grade_5000m_modelagem.parquet")
    df_mod["cd_mun"] = df_mod["cd_mun"].astype(str).str.zfill(7)

    # Filtrar estritamente o treino antes de fazer os merges (nunca tocar no teste)
    df_treino = df_mod[df_mod["conjunto"] == "treino"].copy()
    del df_mod
    gc.collect()

    df_deter = pd.read_parquet(processed_deter_dir / "grade_5000m_deter.parquet")
    df_rec = pd.read_parquet(processed_rec_dir / "grade_5000m_recorrencia.parquet")

    df_treino = df_treino.merge(df_deter, on=["cell_id", "mes_emissao"], how="left")
    for col in FEATURES_CELULA_DETER:
        df_treino[col] = df_treino[col].fillna(0.0).astype(np.float32)
    del df_deter
    gc.collect()

    df_treino = df_treino.merge(df_rec, on=["cell_id", "mes_emissao"], how="left")
    del df_rec
    gc.collect()

    gdf_cells = gpd.read_file(processed_dir / "grade_5000m_celulas.gpkg")
    cell_area_map = dict(zip(gdf_cells["cell_id"].astype(np.int32), gdf_cells["area_km2_dentro_pa"].astype(float)))
    df_treino["area_km2"] = df_treino["cell_id"].map(cell_area_map).astype(np.float32)
    del gdf_cells
    gc.collect()

    # Partições de validação idênticas ao script 14
    df_tr_22 = df_treino[df_treino["mes_alvo"] < "2022-01"].copy()
    df_val_22 = df_treino[df_treino["mes_alvo"].str.startswith("2022-")].copy()
    df_tr_23 = df_treino[df_treino["mes_alvo"] < "2023-01"].copy()
    df_val_23 = df_treino[df_treino["mes_alvo"].str.startswith("2023-")].copy()
    del df_treino
    gc.collect()

    df_tr_22["taxa_retorno_emp"] = df_tr_22["taxa_retorno_emp_d2022"]
    df_val_22["taxa_retorno_emp"] = df_val_22["taxa_retorno_emp_d2022"]
    df_tr_23["taxa_retorno_emp"] = df_tr_23["taxa_retorno_emp_d2023"]
    df_val_23["taxa_retorno_emp"] = df_val_23["taxa_retorno_emp_d2023"]

    top15_val_22 = get_top15_obs_emissao(df_val_22)
    top15_val_23 = get_top15_obs_emissao(df_val_23)

    logger.info(
        f"Grade 5 km | Dobra 2022: treino={len(df_tr_22):,}, val={len(df_val_22):,} | "
        f"Dobra 2023: treino={len(df_tr_23):,}, val={len(df_val_23):,}"
    )

    # Preparar matrizes numpy float32 para treino rápido (mantendo exatamente a ordem original para regressores)
    X_tr_22 = df_tr_22[FEATURES_G2].to_numpy(dtype=np.float32)
    y_tr_22 = df_tr_22["y"].to_numpy(dtype=np.float32)
    X_val_22 = df_val_22[FEATURES_G2].to_numpy(dtype=np.float32)

    X_tr_23 = df_tr_23[FEATURES_G2].to_numpy(dtype=np.float32)
    y_tr_23 = df_tr_23["y"].to_numpy(dtype=np.float32)
    X_val_23 = df_val_23[FEATURES_G2].to_numpy(dtype=np.float32)

    # Preparar dados ordenados por qid=(mes_emissao, cd_mun) para rankers
    df_tr_22_rank, qid_22 = preparar_dados_ranker_grade(df_tr_22)
    X_tr_22_rank = df_tr_22_rank[FEATURES_G2].to_numpy(dtype=np.float32)
    y_tr_22_rank = df_tr_22_rank["y"].to_numpy(dtype=np.int32)
    del df_tr_22_rank, df_tr_22

    df_tr_23_rank, qid_23 = preparar_dados_ranker_grade(df_tr_23)
    X_tr_23_rank = df_tr_23_rank[FEATURES_G2].to_numpy(dtype=np.float32)
    y_tr_23_rank = df_tr_23_rank["y"].to_numpy(dtype=np.int32)
    del df_tr_23_rank, df_tr_23
    gc.collect()

    logger.info(f"Grupos qid=(mes_emissao, cd_mun): dobra 2022={len(np.unique(qid_22)):,}, dobra 2023={len(np.unique(qid_23)):,}")

    # -------------------------------------------------------------------------
    # CHECAGEM OBRIGATÓRIA: Poisson com PARAMS_G2 deve reproduzir 53,2 (±0,1)
    # -------------------------------------------------------------------------
    logger.info("Executando checagem obrigatória do Nível 2 (Poisson com PARAMS_G2)...")
    cfg_poisson = PERDAS_CONFIG[0]
    p22_ref = ajustar_e_prever_grade(
        cfg_poisson, PARAMS_G2, FEATURES_G2,
        X_tr_22, y_tr_22, X_val_22, X_tr_22_rank, y_tr_22_rank, qid_22
    )
    p23_ref = ajustar_e_prever_grade(
        cfg_poisson, PARAMS_G2, FEATURES_G2,
        X_tr_23, y_tr_23, X_val_23, X_tr_23_rank, y_tr_23_rank, qid_23
    )
    s22_ref = avaliar_predicoes_val_grade(df_val_22, p22_ref, top15_val_22) * 100.0
    s23_ref = avaliar_predicoes_val_grade(df_val_23, p23_ref, top15_val_23) * 100.0
    med_ref = (s22_ref + s23_ref) / 2.0
    diff_ref = abs(med_ref - REF_G2_MEDIA)

    logger.info(
        f"Checagem Nível 2 (PARAMS_G2): 2022={s22_ref:.4f}%, 2023={s23_ref:.4f}%, "
        f"Média={med_ref:.4f}% | Referência={REF_G2_MEDIA:.4f}% | |diff|={diff_ref:.4f} p.p."
    )
    if diff_ref > 0.10:
        msg = (
            f"FALHA NA CHECAGEM OBRIGATÓRIA DO NÍVEL 2: "
            f"2022={s22_ref:.4f}%, 2023={s23_ref:.4f}%, Média={med_ref:.4f}% "
            f"(esperado ~53,2%, |diff|={diff_ref:.4f} > 0,10 p.p.). PARANDO."
        )
        logger.error(msg)
        raise ValueError(msg)
    logger.info("CHECAGEM OBRIGATÓRIA DO NÍVEL 2 APROVADA!")

    # Grade de 16 combinações (idêntica ao script 14)
    grade_16 = []
    for md in [4, 6]:
        for lr in [0.05, 0.1]:
            for ne in [300, 600]:
                for mcw in [1, 10]:
                    grade_16.append({
                        "max_depth": md,
                        "learning_rate": lr,
                        "n_estimators": ne,
                        "min_child_weight": mcw
                    })
    assert len(grade_16) == 16

    resultados_grade = []
    tempo_rankers_acum = 0.0
    nota_tempo_rankers = None

    for cfg in PERDAS_CONFIG:
        if cfg["tipo"] == "ranker" and tempo_rankers_acum >= LIMITE_RANKERS_GRADE_S:
            nota_tempo_rankers = (
                f"Limite de 3 horas para rankers atingido ({tempo_rankers_acum:.0f}s); "
                f"{cfg['nome']} omitido conforme protocolo."
            )
            logger.warning(nota_tempo_rankers)
            continue

        t_p = time.time()
        melhor_med = -1.0
        melhor_22 = -1.0
        melhor_23 = -1.0
        melhor_params = None

        for idx_c, p in enumerate(grade_16, start=1):
            t_c = time.time()
            pr22 = ajustar_e_prever_grade(
                cfg, p, FEATURES_G2,
                X_tr_22, y_tr_22, X_val_22, X_tr_22_rank, y_tr_22_rank, qid_22
            )
            pr23 = ajustar_e_prever_grade(
                cfg, p, FEATURES_G2,
                X_tr_23, y_tr_23, X_val_23, X_tr_23_rank, y_tr_23_rank, qid_23
            )
            s22 = avaliar_predicoes_val_grade(df_val_22, pr22, top15_val_22) * 100.0
            s23 = avaliar_predicoes_val_grade(df_val_23, pr23, top15_val_23) * 100.0
            s_med = (s22 + s23) / 2.0

            if s_med > melhor_med:
                melhor_med = s_med
                melhor_22 = s22
                melhor_23 = s23
                melhor_params = dict(p)

            logger.info(
                f"  [{cfg['nome']:13s} | {idx_c:02d}/16] {p} -> "
                f"2022={s22:.3f}%, 2023={s23:.3f}%, Média={s_med:.3f}% ({time.time() - t_c:.1f}s)"
            )

            # Checagem de tempo para rankers: se a projeção de rankers exceder 3h, interrompe rank_ndcg
            if cfg["tipo"] == "ranker":
                tempo_rankers_acum += (time.time() - t_c)
                if cfg["nome"] == "rank_ndcg" and tempo_rankers_acum >= LIMITE_RANKERS_GRADE_S:
                    nota_tempo_rankers = (
                        f"Rankers na grade ultrapassaram 3 horas ({tempo_rankers_acum:.0f}s); "
                        f"rank_ndcg interrompido na combinação {idx_c}/16."
                    )
                    logger.warning(nota_tempo_rankers)
                    break

        logger.info(
            f"-> [Nível 2 | {cfg['nome']:13s}] MELHOR: 2022={melhor_22:.3f}% | 2023={melhor_23:.3f}% | "
            f"Média={melhor_med:.3f}% | Params={melhor_params} (total {time.time() - t_p:.1f}s)"
        )
        resultados_grade.append({
            "perda": cfg["nome"],
            "melhor_combinacao": json.dumps(melhor_params, ensure_ascii=False),
            "dobra_2022": round(melhor_22, 4),
            "dobra_2023": round(melhor_23, 4),
            "media": round(melhor_med, 4),
        })

    df_res_grade = pd.DataFrame(resultados_grade)
    media_poisson_grade = float(df_res_grade.loc[df_res_grade["perda"] == "poisson", "media"].iloc[0])
    df_res_grade["diff_poisson"] = (df_res_grade["media"] - media_poisson_grade).round(4)

    out_csv = out_dir / "perdas_validacao_grade.csv"
    df_res_grade.to_csv(out_csv, index=False, encoding="utf-8")
    logger.info(f"Tabela perdas_validacao_grade.csv salva em '{out_csv}'.")

    print("\n" + "=" * 110)
    print("           PARTE C — VALIDAÇÃO NÍVEL 2 (GRADE 5 KM) — CAPTURAÁREA@10% (%)")
    print("=" * 110)
    print(df_res_grade.to_string(index=False))
    print("=" * 110 + "\n")

    # Regra de decisão Nível 2
    df_nao_poisson = df_res_grade[df_res_grade["perda"] != "poisson"]
    melhor_alt = df_nao_poisson.loc[df_nao_poisson["media"].idxmax()]
    if float(melhor_alt["diff_poisson"]) >= LIMIAR_VITORIA_PP:
        decisao_grade = (
            f"{melhor_alt['perda']} venceu por {fmt_br(float(melhor_alt['diff_poisson']), 2)} pontos; "
            f"teste não executado, aguardar decisão"
        )
        logger.warning(f"AVISO NÍVEL 2: {decisao_grade}")
    else:
        decisao_grade = "Poisson mantida"
        logger.info(f"DECISÃO NÍVEL 2: {decisao_grade} (melhor alternativa: {melhor_alt['perda']} com {melhor_alt['diff_poisson']:+.3f} p.p.).")

    dt = time.time() - t0
    logger.info(f"Parte C concluída em {dt:.1f}s.")
    info_c = {
        "checagem_2022": s22_ref,
        "checagem_2023": s23_ref,
        "checagem_media": med_ref,
        "decisao": decisao_grade,
        "nota_tempo_rankers": nota_tempo_rankers
    }
    return df_res_grade, info_c, dt


# =============================================================================
# PARTE D: RESUMO EM MARKDOWN
# =============================================================================

def gerar_resumo_markdown(
    df_disp: pd.DataFrame,
    df_mun: pd.DataFrame,
    info_b: Dict[str, Any],
    df_grade: pd.DataFrame,
    info_c: Dict[str, Any],
    tempos: Dict[str, float],
    out_dir: Path
) -> Path:
    """Gera data/processed_perda/resultados/perdas_resumo.md."""
    linhas = [
        "# Comparação de Funções de Perda na Validação (Fase 3a)",
        "",
        "Comparação estritamente na validação temporal (dobras 2022 e 2023 por origem móvel, semente 42). "
        "Os conjuntos de teste (2024–2025) e 2026 não foram tocados. Regra de troca: ganho mínimo de **+0,5 ponto** sobre a Poisson.",
        "",
        "## 1. Dispersão do alvo `y` (treino, alvos até 2023-12)",
        "",
        "| Base | Linhas | Proporção de zeros | Média | Variância | Razão var/média | P50 | P90 | P99 | Máximo |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in df_disp.iterrows():
        linhas.append(
            f"| {r['base']} | {fmt_br(r['n_linhas'], 0)} | {fmt_br(r['prop_zeros'] * 100, 2)}% | "
            f"{fmt_br(r['media'], 4)} | {fmt_br(r['variancia'], 4)} | {fmt_br(r['razao_var_media'], 2)} | "
            f"{fmt_br(r['p50'], 0)} | {fmt_br(r['p90'], 0)} | {fmt_br(r['p99'], 0)} | {fmt_br(r['max'], 0)} |"
        )

    linhas.extend([
        "",
        "## 2. Nível 1 (Município) — Validação (Captura@15)",
        "",
        f"- **Checagem obrigatória (`PARAMS_D0`, Poisson):** 2022 = {fmt_br(info_b['checagem_2022'], 2)}%, "
        f"2023 = {fmt_br(info_b['checagem_2023'], 2)}%, média = **{fmt_br(info_b['checagem_media'], 2)}%** (referência: 56,4%).",
        "",
        "| Perda | Melhor combinação | Dobra 2022 (%) | Dobra 2023 (%) | Média (%) | Diferença p/ Poisson (p.p.) |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for _, r in df_mun.iterrows():
        sinal = "+" if r["diff_poisson"] > 0 else ""
        linhas.append(
            f"| `{r['perda']}` | `{r['melhor_combinacao']}` | {fmt_br(r['dobra_2022'], 2)} | "
            f"{fmt_br(r['dobra_2023'], 2)} | {fmt_br(r['media'], 2)} | {sinal}{fmt_br(r['diff_poisson'], 2)} |"
        )
    linhas.extend([
        "",
        f"**Decisão Nível 1:** {info_b['decisao']}",
        "",
        "## 3. Nível 2 (Grade de 5 km) — Validação (CapturaÁrea@10%)",
        "",
        f"- **Checagem obrigatória (`PARAMS_G2`, Poisson):** 2022 = {fmt_br(info_c['checagem_2022'], 2)}%, "
        f"2023 = {fmt_br(info_c['checagem_2023'], 2)}%, média = **{fmt_br(info_c['checagem_media'], 2)}%** (referência: 53,2%).",
    ])
    if info_c.get("nota_tempo_rankers"):
        linhas.append(f"- **Nota de execução:** {info_c['nota_tempo_rankers']}")
    linhas.extend([
        "",
        "| Perda | Melhor combinação | Dobra 2022 (%) | Dobra 2023 (%) | Média (%) | Diferença p/ Poisson (p.p.) |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for _, r in df_grade.iterrows():
        sinal = "+" if r["diff_poisson"] > 0 else ""
        linhas.append(
            f"| `{r['perda']}` | `{r['melhor_combinacao']}` | {fmt_br(r['dobra_2022'], 2)} | "
            f"{fmt_br(r['dobra_2023'], 2)} | {fmt_br(r['media'], 2)} | {sinal}{fmt_br(r['diff_poisson'], 2)} |"
        )
    linhas.extend([
        "",
        f"**Decisão Nível 2:** {info_c['decisao']}",
        "",
        "## 4. Tempos de execução",
        "",
        f"- Parte A (dispersão do alvo): {fmt_br(tempos['parte_a_s'], 1)} s",
        f"- Parte B (Nível 1 — município): {fmt_br(tempos['parte_b_s'], 1)} s",
        f"- Parte C (Nível 2 — grade 5 km): {fmt_br(tempos['parte_c_s'], 1)} s",
        f"- Total: {fmt_br(tempos['total_s'], 1)} s",
        ""
    ])

    out_md = out_dir / "perdas_resumo.md"
    out_md.write_text("\n".join(linhas), encoding="utf-8")
    logger.info(f"Resumo salvo em '{out_md}'.")
    return out_md


def main():
    t_global = time.time()
    logger.info("=== INICIANDO SCRIPT 18: FUNÇÕES DE PERDA ALTERNATIVAS (FASE 3a) ===")

    # Garantir resolução de caminhos relativa à pasta APP/
    app_dir = Path(__file__).resolve().parents[2]
    processed_dir = app_dir / "data" / "processed"
    processed_deter_dir = app_dir / "data" / "processed_deter"
    processed_rec_dir = app_dir / "data" / "processed_recorrencia"
    out_dir = app_dir / "data" / "processed_perda" / "resultados"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Parte A
    df_disp, dt_a = executar_parte_a(processed_dir, out_dir)

    # Parte B
    df_mun, info_b, dt_b = executar_parte_b(processed_dir, out_dir)

    # Parte C
    df_grade, info_c, dt_c = executar_parte_c(processed_dir, processed_deter_dir, processed_rec_dir, out_dir)

    # Parte D
    dt_total = time.time() - t_global
    tempos = {
        "parte_a_s": dt_a,
        "parte_b_s": dt_b,
        "parte_c_s": dt_c,
        "total_s": dt_total
    }
    gerar_resumo_markdown(df_disp, df_mun, info_b, df_grade, info_c, tempos, out_dir)

    logger.info(
        f"=== SCRIPT 18 CONCLUÍDO EM {dt_total:.1f}s "
        f"(Parte A: {dt_a:.1f}s | Parte B: {dt_b:.1f}s | Parte C: {dt_c:.1f}s) ==="
    )


if __name__ == "__main__":
    main()
