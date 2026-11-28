"""
Módulo 19 — Escolha dos Hiperparâmetros da Grade com Top-15 Previsto (Fase 3b) (Projeto APHIM)
Dissertação de Mestrado: Priorização Espacial Mensal para Ação contra Queimadas no Pará.

Objetivos:
- Parte A: Gerar o top-15 previsto pelo Nível 1 (D0, Poisson) na validação (dobras 2022 e 2023),
  verificar a reprodução de 56,4% (±0,1 p.p.), salvar top15_previsto_validacao.csv e medir a
  coincidência média mensal com o top-15 observado em t.
- Parte B: Treinar cada uma das 16 combinações de hiperparâmetros da grade G2 (Poisson, 27 atributos)
  uma única vez por dobra e avaliar a mesma previsão sob os dois critérios:
    - obs_t: 15 municípios com mais focos observados em t (critério do script 14);
    - prev_t1: 15 municípios previstos pelo Nível 1 para t+1 (Parte A).
  Verificar a reprodução de 53,2% (±0,1 p.p.) para PARAMS_G2 em obs_t e salvar selecao_combinacoes.csv.
- Parte C: Gerar selecao_resumo.md com melhor combinação por critério, correlação de Spearman,
  diferença em prev_t1 frente a PARAMS_G2 e decisão final.

Regras estritas:
- Não alterar nenhum arquivo em data/processed*/ nem os scripts existentes.
- Não tocar no conjunto de teste (2024-2025) nem em 2026.
- Importar funções dos scripts 14, 17 e 18 via importlib, sem copiar código.
- Semente 42 em tudo.
"""

import os
import sys
import json
import time
import gc
import importlib.util
from pathlib import Path
from typing import Dict, List, Tuple, Any

import numpy as np
import pandas as pd
import geopandas as gpd
from scipy.stats import spearmanr

APP_DIR = Path(__file__).resolve().parents[2]
sys.path.append(str(APP_DIR))
from src.utils.logger import setup_logger

logger = setup_logger("processamento_19_selecao_top15")


def carregar_modulo(nome: str, caminho: Path):
    """Importa dinamicamente um módulo Python existente pelo caminho."""
    spec = importlib.util.spec_from_file_location(nome, str(caminho))
    if spec is None or spec.loader is None:
        raise ImportError(f"Não foi possível carregar o módulo '{nome}' em '{caminho}'.")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# Importar scripts 14, 17 e 18 sem duplicar código
PROC_DIR = Path(__file__).resolve().parent
mod14 = carregar_modulo("mod14_recorrencia_grade", PROC_DIR / "14_recorrencia_grade.py")
mod17 = carregar_modulo("mod17_teste_2026_modelos", PROC_DIR / "17_teste_2026_modelos.py")
mod18 = carregar_modulo("mod18_funcoes_perda", PROC_DIR / "18_funcoes_perda.py")

# Garantir consistência entre 17 e 18
assert set(mod17.FEATURES_D0) == set(mod18.FEATURES_D0_CANONICA), "Divergência nos 20 atributos D0."
assert mod17.PARAMS_D0 == mod18.PARAMS_D0, "Divergência em PARAMS_D0."
assert mod17.PARAMS_G2 == mod18.PARAMS_G2, "Divergência em PARAMS_G2."

LIMIAR_MUDANCA_PP = 0.5


def avaliar_grade_com_top15(
    df_val: pd.DataFrame,
    preds: np.ndarray,
    top15_dict: Dict[str, List[str]]
) -> float:
    """Calcula CapturaÁrea@10% média mensal usando calcular_captura_area_mes do script 14."""
    df_v = df_val[["cell_id", "cd_mun", "mes_alvo", "y", "area_km2"]].copy()
    df_v["pred"] = preds
    scores = [
        mod14.calcular_captura_area_mes(df_v[df_v["mes_alvo"] == m], "pred", top15_dict[m], pct_area_k=10.0)
        for m in sorted(df_v["mes_alvo"].unique())
    ]
    return float(np.mean(scores))


def executar_parte_a(
    processed_dir: Path,
    out_dir: Path
) -> Tuple[Dict[str, List[str]], Dict[str, List[str]], Dict[str, Any], float]:
    """
    Parte A: Treina o Nível 1 (D0, Poisson) nas dobras 2022 e 2023,
    verifica Captura@15 = 56,4 (±0,1) e salva top15_previsto_validacao.csv.
    """
    t0 = time.time()
    logger.info("=== PARTE A: TOP-15 PREVISTO PELO NÍVEL 1 NA VALIDAÇÃO (DOBRAS 2022 E 2023) ===")

    df_mod = pd.read_parquet(processed_dir / "aphim_modelagem_v2.parquet")
    df_mod["cd_mun"] = df_mod["cd_mun"].astype(str).str.zfill(7)

    df_treino = df_mod[df_mod["conjunto"] == "treino"].copy()
    df_tr_22 = df_treino[(df_treino["mes_alvo"] >= "2020-02") & (df_treino["mes_alvo"] <= "2021-12")].copy()
    df_val_22 = df_treino[df_treino["mes_alvo"].str.startswith("2022-")].copy()
    df_tr_23 = df_treino[(df_treino["mes_alvo"] >= "2020-02") & (df_treino["mes_alvo"] <= "2022-12")].copy()
    df_val_23 = df_treino[df_treino["mes_alvo"].str.startswith("2023-")].copy()

    cfg_poisson = mod18.PERDAS_CONFIG[0]
    feats_d0 = mod18.FEATURES_D0_CANONICA
    params_d0 = mod18.PARAMS_D0

    preds_22 = mod18.ajustar_e_prever_municipio(
        cfg_poisson, params_d0, feats_d0, df_tr_22, df_val_22, df_tr_22, None
    )
    preds_23 = mod18.ajustar_e_prever_municipio(
        cfg_poisson, params_d0, feats_d0, df_tr_23, df_val_23, df_tr_23, None
    )

    c22 = mod18.avaliar_predicoes_val_municipio(df_val_22, preds_22) * 100.0
    c23 = mod18.avaliar_predicoes_val_municipio(df_val_23, preds_23) * 100.0
    c_med = (c22 + c23) / 2.0
    diff_ref = abs(c_med - mod18.REF_D0_MEDIA)

    logger.info(
        f"Checagem obrigatória Nível 1 (PARAMS_D0): 2022={c22:.4f}%, 2023={c23:.4f}%, "
        f"Média={c_med:.4f}% | Referência={mod18.REF_D0_MEDIA:.4f}% | |diff|={diff_ref:.4f} p.p."
    )
    if diff_ref > 0.10:
        msg = (
            f"FALHA NA CHECAGEM OBRIGATÓRIA DA PARTE A (NÍVEL 1): "
            f"2022={c22:.4f}%, 2023={c23:.4f}%, Média={c_med:.4f}% "
            f"(esperado ~56,4%, |diff|={diff_ref:.4f} > 0,10 p.p.). PARANDO."
        )
        logger.error(msg)
        raise ValueError(msg)
    logger.info("CHECAGEM OBRIGATÓRIA DA PARTE A APROVADA!")

    # Extrair top-15 previsto por mês em cada dobra (mesma regra de desempate: pred desc, cd_mun asc)
    registros_top15 = []
    top15_prev_22: Dict[str, List[str]] = {}
    top15_prev_23: Dict[str, List[str]] = {}

    for dobra, df_v, preds, destino in [
        (2022, df_val_22, preds_22, top15_prev_22),
        (2023, df_val_23, preds_23, top15_prev_23),
    ]:
        df_tmp = df_v[["cd_mun", "mes_emissao", "mes_alvo"]].copy()
        df_tmp["pred"] = preds
        for m_alvo in sorted(df_tmp["mes_alvo"].unique()):
            sub = df_tmp[df_tmp["mes_alvo"] == m_alvo].sort_values(
                by=["pred", "cd_mun"], ascending=[False, True]
            ).head(15)
            destino[m_alvo] = sub["cd_mun"].tolist()
            m_emissao = str(sub["mes_emissao"].iloc[0])
            for pos, cd_m in enumerate(destino[m_alvo], start=1):
                registros_top15.append({
                    "dobra": dobra,
                    "mes_emissao": m_emissao,
                    "mes_alvo": m_alvo,
                    "cd_mun": cd_m,
                    "posicao": pos
                })

    df_top15_out = pd.DataFrame(registros_top15)
    out_csv = out_dir / "top15_previsto_validacao.csv"
    df_top15_out.to_csv(out_csv, index=False, encoding="utf-8")
    logger.info(f"Arquivo top15_previsto_validacao.csv salvo em '{out_csv}' ({len(df_top15_out)} linhas).")

    dt = time.time() - t0
    info_a = {
        "cap15_2022": c22,
        "cap15_2023": c23,
        "cap15_media": c_med,
    }
    logger.info(f"Parte A concluída em {dt:.1f}s.")
    return top15_prev_22, top15_prev_23, info_a, dt


def executar_parte_b(
    processed_dir: Path,
    processed_deter_dir: Path,
    processed_rec_dir: Path,
    top15_prev_22: Dict[str, List[str]],
    top15_prev_23: Dict[str, List[str]],
    out_dir: Path
) -> Tuple[pd.DataFrame, Dict[str, Any], float]:
    """
    Parte B: Avalia as 16 combinações de hiperparâmetros da grade G2 (Poisson)
    uma única vez por dobra sob obs_t e prev_t1.
    """
    t0 = time.time()
    logger.info("=== PARTE B: 16 COMBINAÇÕES DA GRADE G2 COM TOP-15 OBSERVADO (obs_t) x PREVISTO (prev_t1) ===")

    logger.info("Carregando base de treino da grade de 5 km (base + DETER + recorrência)...")
    df_mod = pd.read_parquet(processed_dir / "grade_5000m_modelagem.parquet")
    df_mod["cd_mun"] = df_mod["cd_mun"].astype(str).str.zfill(7)

    # Filtrar estritamente treino antes dos merges (nunca tocar no teste)
    df_treino = df_mod[df_mod["conjunto"] == "treino"].copy()
    del df_mod
    gc.collect()

    df_deter = pd.read_parquet(processed_deter_dir / "grade_5000m_deter.parquet")
    df_rec = pd.read_parquet(processed_rec_dir / "grade_5000m_recorrencia.parquet")

    df_treino = df_treino.merge(df_deter, on=["cell_id", "mes_emissao"], how="left")
    for col in mod14.FEATURES_CELULA_DETER:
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

    # Top-15 observado em t (exatamente via get_top15_obs_emissao do script 14)
    top15_obs_22 = mod14.get_top15_obs_emissao(df_val_22)
    top15_obs_23 = mod14.get_top15_obs_emissao(df_val_23)

    # Medir coincidência entre top-15 observado em t e top-15 previsto para t+1
    coinc_22 = [len(set(top15_obs_22[m]) & set(top15_prev_22[m])) for m in sorted(top15_obs_22.keys())]
    coinc_23 = [len(set(top15_obs_23[m]) & set(top15_prev_23[m])) for m in sorted(top15_obs_23.keys())]
    coinc_todas = coinc_22 + coinc_23
    coinc_media_22 = float(np.mean(coinc_22))
    coinc_media_23 = float(np.mean(coinc_23))
    coinc_media_geral = float(np.mean(coinc_todas))

    print("\n" + "=" * 90)
    print("         COINCIDÊNCIA ENTRE TOP-15 OBSERVADO EM t E TOP-15 PREVISTO PARA t+1")
    print("=" * 90)
    print(f"• Dobra 2022 (12 meses): média = {coinc_media_22:.2f} / 15 ({coinc_media_22 / 15 * 100:.1f}%) | min={min(coinc_22)}, max={max(coinc_22)}")
    print(f"• Dobra 2023 (12 meses): média = {coinc_media_23:.2f} / 15 ({coinc_media_23 / 15 * 100:.1f}%) | min={min(coinc_23)}, max={max(coinc_23)}")
    print(f"• Geral (24 meses):      média = {coinc_media_geral:.2f} / 15 ({coinc_media_geral / 15 * 100:.1f}%)")
    print("=" * 90 + "\n")
    logger.info(
        f"Coincidência média mensal entre top-15 obs_t e prev_t1: "
        f"{coinc_media_geral:.2f}/15 (2022={coinc_media_22:.2f}/15, 2023={coinc_media_23:.2f}/15)."
    )

    feats_g2 = mod18.FEATURES_G2
    assert len(feats_g2) == 27

    X_tr_22 = df_tr_22[feats_g2].to_numpy(dtype=np.float32)
    y_tr_22 = df_tr_22["y"].to_numpy(dtype=np.float32)
    X_val_22 = df_val_22[feats_g2].to_numpy(dtype=np.float32)
    del df_tr_22

    X_tr_23 = df_tr_23[feats_g2].to_numpy(dtype=np.float32)
    y_tr_23 = df_tr_23["y"].to_numpy(dtype=np.float32)
    X_val_23 = df_val_23[feats_g2].to_numpy(dtype=np.float32)
    del df_tr_23
    gc.collect()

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

    cfg_poisson = mod18.PERDAS_CONFIG[0]
    registros = []
    checagem_g2_obs = None

    for idx_c, p in enumerate(grade_16, start=1):
        t_c = time.time()
        # Treinar uma única vez por dobra
        pr22 = mod18.ajustar_e_prever_grade(
            cfg_poisson, p, feats_g2, X_tr_22, y_tr_22, X_val_22, X_tr_22, y_tr_22, None
        )
        pr23 = mod18.ajustar_e_prever_grade(
            cfg_poisson, p, feats_g2, X_tr_23, y_tr_23, X_val_23, X_tr_23, y_tr_23, None
        )

        # Avaliar a mesma previsão sob os dois critérios
        obs_22 = avaliar_grade_com_top15(df_val_22, pr22, top15_obs_22) * 100.0
        obs_23 = avaliar_grade_com_top15(df_val_23, pr23, top15_obs_23) * 100.0
        obs_med = (obs_22 + obs_23) / 2.0

        prev_22 = avaliar_grade_com_top15(df_val_22, pr22, top15_prev_22) * 100.0
        prev_23 = avaliar_grade_com_top15(df_val_23, pr23, top15_prev_23) * 100.0
        prev_med = (prev_22 + prev_23) / 2.0

        if p == mod18.PARAMS_G2:
            checagem_g2_obs = (obs_22, obs_23, obs_med)
            diff_g2 = abs(obs_med - mod18.REF_G2_MEDIA)
            logger.info(
                f"Checagem obrigatória Nível 2 (PARAMS_G2 em obs_t): "
                f"2022={obs_22:.4f}%, 2023={obs_23:.4f}%, Média={obs_med:.4f}% | "
                f"Referência={mod18.REF_G2_MEDIA:.4f}% | |diff|={diff_g2:.4f} p.p."
            )
            if diff_g2 > 0.10:
                msg = (
                    f"FALHA NA CHECAGEM OBRIGATÓRIA DA PARTE B (PARAMS_G2 em obs_t): "
                    f"2022={obs_22:.4f}%, 2023={obs_23:.4f}%, Média={obs_med:.4f}% "
                    f"(esperado ~53,2%, |diff|={diff_g2:.4f} > 0,10 p.p.). PARANDO."
                )
                logger.error(msg)
                raise ValueError(msg)
            logger.info("CHECAGEM OBRIGATÓRIA DA PARTE B APROVADA!")

        logger.info(
            f"  [{idx_c:02d}/16] {p} -> "
            f"obs_t={obs_med:.3f}% (22:{obs_22:.3f}, 23:{obs_23:.3f}) | "
            f"prev_t1={prev_med:.3f}% (22:{prev_22:.3f}, 23:{prev_23:.3f}) ({time.time() - t_c:.1f}s)"
        )

        registros.append({
            "combinacao": json.dumps(p, ensure_ascii=False),
            "obs_t_2022": round(obs_22, 4),
            "obs_t_2023": round(obs_23, 4),
            "obs_t_media": round(obs_med, 4),
            "prev_t1_2022": round(prev_22, 4),
            "prev_t1_2023": round(prev_23, 4),
            "prev_t1_media": round(prev_med, 4),
        })

    assert checagem_g2_obs is not None, "PARAMS_G2 não encontrado na grade de 16 combinações."

    df_sel = pd.DataFrame(registros)
    df_sel["pos_obs_t"] = df_sel["obs_t_media"].rank(ascending=False, method="min").astype(int)
    df_sel["pos_prev_t1"] = df_sel["prev_t1_media"].rank(ascending=False, method="min").astype(int)

    out_csv = out_dir / "selecao_combinacoes.csv"
    df_sel.to_csv(out_csv, index=False, encoding="utf-8")
    logger.info(f"Tabela selecao_combinacoes.csv salva em '{out_csv}'.")

    print("\n" + "=" * 125)
    print("       PARTE B — 16 COMBINAÇÕES DA GRADE G2: TOP-15 OBSERVADO (obs_t) x TOP-15 PREVISTO (prev_t1)")
    print("=" * 125)
    print(df_sel.sort_values("pos_prev_t1").to_string(index=False))
    print("=" * 125 + "\n")

    dt = time.time() - t0
    info_b = {
        "checagem_g2_obs_2022": checagem_g2_obs[0],
        "checagem_g2_obs_2023": checagem_g2_obs[1],
        "checagem_g2_obs_media": checagem_g2_obs[2],
        "coinc_media_2022": coinc_media_22,
        "coinc_media_2023": coinc_media_23,
        "coinc_media_geral": coinc_media_geral,
        "coinc_min": int(min(coinc_todas)),
        "coinc_max": int(max(coinc_todas)),
    }
    logger.info(f"Parte B concluída em {dt:.1f}s.")
    return df_sel, info_b, dt


def gerar_resumo_markdown(
    df_sel: pd.DataFrame,
    info_a: Dict[str, Any],
    info_b: Dict[str, Any],
    tempos: Dict[str, float],
    out_dir: Path
) -> Tuple[Path, str]:
    """Parte C: gera data/processed_selecao/resultados/selecao_resumo.md."""
    fmt_br = mod18.fmt_br

    row_melhor_obs = df_sel.loc[df_sel["obs_t_media"].idxmax()]
    row_melhor_prev = df_sel.loc[df_sel["prev_t1_media"].idxmax()]

    params_g2_str = json.dumps(mod18.PARAMS_G2, ensure_ascii=False)
    row_g2 = df_sel[df_sel["combinacao"] == params_g2_str].iloc[0]

    sp_res = spearmanr(df_sel["obs_t_media"].values, df_sel["prev_t1_media"].values)
    rho = float(sp_res.statistic)
    p_rho = float(sp_res.pvalue)

    diff_prev_g2 = float(row_melhor_prev["prev_t1_media"]) - float(row_g2["prev_t1_media"])
    mesma_combinacao = (row_melhor_obs["combinacao"] == row_melhor_prev["combinacao"])

    if mesma_combinacao or diff_prev_g2 < LIMIAR_MUDANCA_PP:
        decisao = "Escolha mantida"
        logger.info(
            f"DECISÃO: {decisao} (mesma_combinacao={mesma_combinacao}, "
            f"diff_prev_t1={diff_prev_g2:+.4f} p.p.)."
        )
    else:
        decisao = (
            f"A escolha muda: {row_melhor_prev['combinacao']} ganha "
            f"{fmt_br(diff_prev_g2, 2)} pontos em prev_t1; teste não executado, aguardar decisão"
        )
        logger.warning(f"AVISO: {decisao}")

    linhas = [
        "# Escolha dos Hiperparâmetros da Grade com Top-15 Previsto (Fase 3b)",
        "",
        "Avaliação estritamente na validação temporal (dobras 2022 e 2023 por origem móvel, semente 42). "
        "Os conjuntos de teste (2024–2025) e 2026 não foram tocados.",
        "",
        "## 1. Checagens obrigatórias e coincidência dos top-15",
        "",
        f"- **Nível 1 (`PARAMS_D0`, Poisson):** Captura@15 2022 = {fmt_br(info_a['cap15_2022'], 2)}%, "
        f"2023 = {fmt_br(info_a['cap15_2023'], 2)}%, média = **{fmt_br(info_a['cap15_media'], 2)}%** (referência: 56,4%).",
        f"- **Nível 2 (`PARAMS_G2` em `obs_t`, Poisson):** CapturaÁrea@10% 2022 = {fmt_br(info_b['checagem_g2_obs_2022'], 2)}%, "
        f"2023 = {fmt_br(info_b['checagem_g2_obs_2023'], 2)}%, média = **{fmt_br(info_b['checagem_g2_obs_media'], 2)}%** (referência: 53,2%).",
        f"- **Coincidência média entre top-15 observado em `t` e previsto para `t+1`:** "
        f"**{fmt_br(info_b['coinc_media_geral'], 2)} / 15** ({fmt_br(info_b['coinc_media_geral'] / 15 * 100, 1)}%) nos 24 meses "
        f"(2022: {fmt_br(info_b['coinc_media_2022'], 2)}/15; 2023: {fmt_br(info_b['coinc_media_2023'], 2)}/15; "
        f"mínimo = {info_b['coinc_min']}, máximo = {info_b['coinc_max']}).",
        "",
        "## 2. Comparação dos critérios (`obs_t` vs `prev_t1`)",
        "",
        f"- **Melhor combinação por `obs_t`:** `{row_melhor_obs['combinacao']}` — "
        f"média `obs_t` = **{fmt_br(row_melhor_obs['obs_t_media'], 2)}%** "
        f"(2022: {fmt_br(row_melhor_obs['obs_t_2022'], 2)}%, 2023: {fmt_br(row_melhor_obs['obs_t_2023'], 2)}%), "
        f"média `prev_t1` = {fmt_br(row_melhor_obs['prev_t1_media'], 2)}% (posição {int(row_melhor_obs['pos_prev_t1'])} em `prev_t1`).",
        f"- **Melhor combinação por `prev_t1`:** `{row_melhor_prev['combinacao']}` — "
        f"média `prev_t1` = **{fmt_br(row_melhor_prev['prev_t1_media'], 2)}%** "
        f"(2022: {fmt_br(row_melhor_prev['prev_t1_2022'], 2)}%, 2023: {fmt_br(row_melhor_prev['prev_t1_2023'], 2)}%), "
        f"média `obs_t` = {fmt_br(row_melhor_prev['obs_t_media'], 2)}% (posição {int(row_melhor_prev['pos_obs_t'])} em `obs_t`).",
        f"- **Correlação de Spearman entre as ordens das 16 combinações:** "
        f"ρ = **{fmt_br(rho, 4)}** (p = {p_rho:.4e}).",
        f"- **Diferença em `prev_t1` entre a melhor combinação por `prev_t1` e `PARAMS_G2`:** "
        f"**+{fmt_br(diff_prev_g2, 2)} p.p.** "
        f"({fmt_br(row_melhor_prev['prev_t1_media'], 2)}% vs {fmt_br(row_g2['prev_t1_media'], 2)}%, "
        f"`PARAMS_G2` em posição {int(row_g2['pos_prev_t1'])}/16 em `prev_t1`).",
        "",
        "## 3. Tabela das 16 combinações (ordenada por `prev_t1`)",
        "",
        "| Combinação | `obs_t` 2022 (%) | `obs_t` 2023 (%) | `obs_t` média (%) | Pos. `obs_t` | `prev_t1` 2022 (%) | `prev_t1` 2023 (%) | `prev_t1` média (%) | Pos. `prev_t1` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for _, r in df_sel.sort_values("pos_prev_t1").iterrows():
        linhas.append(
            f"| `{r['combinacao']}` | {fmt_br(r['obs_t_2022'], 2)} | {fmt_br(r['obs_t_2023'], 2)} | "
            f"{fmt_br(r['obs_t_media'], 2)} | {int(r['pos_obs_t'])} | "
            f"{fmt_br(r['prev_t1_2022'], 2)} | {fmt_br(r['prev_t1_2023'], 2)} | "
            f"{fmt_br(r['prev_t1_media'], 2)} | {int(r['pos_prev_t1'])} |"
        )

    linhas.extend([
        "",
        "## 4. Tempos de execução",
        "",
        f"- Parte A (top-15 previsto na validação): {fmt_br(tempos['parte_a_s'], 1)} s",
        f"- Parte B (16 combinações sob `obs_t` e `prev_t1`): {fmt_br(tempos['parte_b_s'], 1)} s",
        f"- Total: {fmt_br(tempos['total_s'], 1)} s",
        "",
        f"**Decisão:** {decisao}",
        ""
    ])

    out_md = out_dir / "selecao_resumo.md"
    out_md.write_text("\n".join(linhas), encoding="utf-8")
    logger.info(f"Resumo salvo em '{out_md}'.")
    return out_md, decisao


def main():
    t_global = time.time()
    logger.info("=== INICIANDO SCRIPT 19: SELEÇÃO DE HIPERPARÂMETROS COM TOP-15 PREVISTO (FASE 3b) ===")

    processed_dir = APP_DIR / "data" / "processed"
    processed_deter_dir = APP_DIR / "data" / "processed_deter"
    processed_rec_dir = APP_DIR / "data" / "processed_recorrencia"
    out_dir = APP_DIR / "data" / "processed_selecao" / "resultados"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Parte A
    top15_prev_22, top15_prev_23, info_a, dt_a = executar_parte_a(processed_dir, out_dir)

    # Parte B
    df_sel, info_b, dt_b = executar_parte_b(
        processed_dir, processed_deter_dir, processed_rec_dir,
        top15_prev_22, top15_prev_23, out_dir
    )

    # Parte C
    dt_total = time.time() - t_global
    tempos = {
        "parte_a_s": dt_a,
        "parte_b_s": dt_b,
        "total_s": dt_total
    }
    _, decisao = gerar_resumo_markdown(df_sel, info_a, info_b, tempos, out_dir)

    logger.info(
        f"=== SCRIPT 19 CONCLUÍDO EM {dt_total:.1f}s "
        f"(Parte A: {dt_a:.1f}s | Parte B: {dt_b:.1f}s) | Decisão: {decisao} ==="
    )


if __name__ == "__main__":
    main()
