"""
Módulo 20 — Classes de Risco ELECTRE Tri-B com Calibração OOF do Perigo (Projeto APHIM)
Dissertação de Mestrado: Priorização Espacial Mensal para Ação contra Queimadas no Pará.

Objetivos:
- Parte A: Gerar previsões fora da amostra (OOF) no treino (anos 2021, 2022 e 2023)
  usando XGBRegressor (count:poisson, tree_method="hist", random_state=42, PARAMS_D0, FEATURES_D0).
  Checagem obrigatória 1: total = 5.184 previsões (144 municípios x 36 meses).
- Parte B: Classificar os 3.456 município-meses do teste (2024–2025) pelo ELECTRE Tri-B
  com duas calibrações da ECDF do perigo:
    - obs: ECDF do y observado no treino (versão oficial atual);
    - oof: ECDF das 5.184 previsões OOF da Parte A.
  Checagem obrigatória 2: obs reproduz 100% de electre_classes_teste.parquet.
  Checagem obrigatória 3: todas as medidas batem com a referência (|diff| <= 0,1).
- Parte C: Gerar hibrido_oof_mensal.csv com Captura@15 (total e em floresta) de perigo_isolado e hibrido_B.
- Parte E: Gerar calibracao_oof_resumo.md com checagens, tabela obs x oof, top-15 de set/2024 e tempo.

Regras estritas:
- Não alterar nenhum arquivo em data/processed/ nem os scripts 01 a 19.
- Não retreinar o modelo de teste; usar features_v2_predicoes_teste.parquet (pred_vencedor).
- Importar funções de 05 e 17 via importlib, sem copiar código.
- Semente 42 em tudo.
"""

import os
import sys
import time
import tempfile
import importlib.util
from pathlib import Path
from typing import Dict, List, Tuple, Any

import numpy as np
import pandas as pd
import xgboost as xgb

APP_DIR = Path(__file__).resolve().parents[2]
sys.path.append(str(APP_DIR))
from src.utils.logger import setup_logger

logger = setup_logger("processamento_20_electre_calibracao_oof")

CLASSE_ORDEM_MAP = {"Baixo": 1, "Moderado": 2, "Alto": 3, "Critico": 4}
ORDEM_CLASSE_MAP = {1: "Baixo", 2: "Moderado", 3: "Alto", 4: "Critico"}
CLASSES_ORDENADAS = ["Baixo", "Moderado", "Alto", "Critico"]


def carregar_modulo(nome: str, caminho: Path):
    """Importa dinamicamente um módulo Python existente pelo caminho."""
    spec = importlib.util.spec_from_file_location(nome, str(caminho))
    if spec is None or spec.loader is None:
        raise ImportError(f"Não foi possível carregar o módulo '{nome}' em '{caminho}'.")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def fmt_br(x: float, casas: int = 2) -> str:
    """Formata número no padrão brasileiro (ponto de milhar, vírgula decimal)."""
    if pd.isna(x):
        return "–"
    if casas == 0:
        return f"{x:,.0f}".replace(",", ".")
    return f"{x:,.{casas}f}".replace(",", "X").replace(".", ",").replace("X", ".")


# Importar scripts 05 e 17 sem duplicar código
PROC_DIR = Path(__file__).resolve().parent
mod05 = carregar_modulo("mod05_vulnerabilidade_electre", PROC_DIR / "05_vulnerabilidade_electre.py")
mod17 = carregar_modulo("mod17_teste_2026_modelos", PROC_DIR / "17_teste_2026_modelos.py")

carregar_config = mod05.carregar_config
calcular_ahp = mod05.calcular_ahp
calcular_indice_vulnerabilidade = mod05.calcular_indice_vulnerabilidade
classificar_alternativa_electre_tri_b = mod05.classificar_alternativa_electre_tri_b
FEATURES_D0 = mod17.FEATURES_D0
PARAMS_D0 = mod17.PARAMS_D0


def gerar_previsoes_oof_treino(df_mod: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    """
    Parte A: Gera previsões fora da amostra no treino para os anos 2021, 2022 e 2023.
    """
    logger.info("=== PARTE A: PREVISÕES FORA DA AMOSTRA (OOF) NO TREINO (2021, 2022, 2023) ===")
    df_treino = df_mod[df_mod["conjunto"] == "treino"].copy()

    dfs_oof = []
    for ano in [2021, 2022, 2023]:
        fim_treino = f"{ano - 1}-12"
        df_tr = df_treino[(df_treino["mes_alvo"] >= "2020-02") & (df_treino["mes_alvo"] <= fim_treino)]
        df_val = df_treino[df_treino["mes_alvo"].str.startswith(f"{ano}-")].copy()

        model = xgb.XGBRegressor(
            **PARAMS_D0,
            objective="count:poisson",
            tree_method="hist",
            random_state=42
        )
        model.fit(df_tr[FEATURES_D0], df_tr["y"].values)
        preds = np.maximum(0.0, model.predict(df_val[FEATURES_D0]))

        sub_out = df_val[["cd_mun", "mes_alvo", "y"]].copy()
        sub_out["pred_oof"] = preds.astype(float)
        dfs_oof.append(sub_out)
        logger.info(f"Ano {ano}: treino={len(df_tr):,} linhas (<= {fim_treino}), previsões={len(sub_out):,} linhas.")

    df_oof = pd.concat(dfs_oof, ignore_index=True)

    # Checagem obrigatória 1: exatamente 5.184 previsões
    n_oof = len(df_oof)
    logger.info(f"Checagem obrigatória 1: total de previsões OOF = {n_oof:,} (esperado: 5.184).")
    if n_oof != 5184:
        msg = f"FALHA NA CHECAGEM OBRIGATÓRIA 1: esperado 5.184 previsões OOF, obtido {n_oof}."
        logger.error(msg)
        raise ValueError(msg)
    logger.info("CHECAGEM OBRIGATÓRIA 1 APROVADA (5.184 previsões)!")

    out_parquet = out_dir / "predicoes_oof_treino.parquet"
    df_oof.to_parquet(out_parquet, index=False)
    logger.info(f"Previsões OOF salvas em '{out_parquet}'.")
    return df_oof


def criar_ecdf(sorted_arr: np.ndarray):
    """ECDF empírica (idêntica à do script 05)."""
    n = float(len(sorted_arr))
    return lambda v: np.searchsorted(sorted_arr, v, side="right") / n


def calcular_captura15_mensal(
    df_teste: pd.DataFrame,
    col_classe_ord: str,
    col_pred: str,
    usar_classe: bool
) -> pd.DataFrame:
    """
    Calcula Captura@15 mensal (total e fogo em floresta) para cada mês do teste.
    - Se usar_classe=True (híbrido B): ordena por col_classe_ord desc, col_pred desc, cd_mun asc.
    - Se usar_classe=False (perigo_isolado): ordena por col_pred desc, cd_mun asc.
    """
    registros = []
    for mes in sorted(df_teste["mes_alvo"].unique()):
        sub = df_teste[df_teste["mes_alvo"] == mes]
        if usar_classe:
            sub_s = sub.sort_values(
                by=[col_classe_ord, col_pred, "cd_mun"],
                ascending=[False, False, True]
            )
        else:
            sub_s = sub.sort_values(
                by=[col_pred, "cd_mun"],
                ascending=[False, True]
            )
        top15 = sub_s.iloc[:15]

        tot_y = float(sub["y"].sum())
        cap_total = float(top15["y"].sum() / tot_y) if tot_y > 0 else 0.0

        tot_fl = float(sub["focos_floresta"].sum())
        cap_fl = float(top15["focos_floresta"].sum() / tot_fl) if tot_fl > 0 else 0.0

        registros.append({
            "mes_alvo": mes,
            "captura_15": cap_total,
            "captura_floresta_15": cap_fl
        })
    return pd.DataFrame(registros)


def calcular_moda_anual(df_teste: pd.DataFrame, col_classe: str) -> pd.Series:
    """
    Calcula a moda anual por (cd_mun, ano).
    Em caso de empate, escolhe a classe mais alta (Critico > Alto > Moderado > Baixo).
    """
    df_tmp = df_teste[["cd_mun", "ano", col_classe]].copy()
    df_tmp["ord"] = df_tmp[col_classe].map(CLASSE_ORDEM_MAP)

    def moda_empate_alta(s: pd.Series) -> str:
        vc = s.value_counts()
        max_freq = vc.max()
        candidatas = vc[vc == max_freq].index.tolist()
        melhor_ord = max(candidatas)
        return ORDEM_CLASSE_MAP[melhor_ord]

    return df_tmp.groupby(["cd_mun", "ano"])["ord"].apply(moda_empate_alta)


def entropia_normalizada(classes_series: pd.Series) -> float:
    """Calcula H_norm = -sum(pi * ln(pi)) / ln(4)."""
    props = classes_series.value_counts(normalize=True).values
    props = props[props > 0]
    return float(-np.sum(props * np.log(props)) / np.log(4.0))


def main():
    t_start = time.time()
    logger.info("=== INICIANDO ETAPA 20: CLASSES DE RISCO COM CALIBRAÇÃO OOF DO PERIGO ===")

    # Garantir CWD = APP/ para carregar_config() do script 05
    os.chdir(APP_DIR)
    config = carregar_config()
    processed_dir = APP_DIR / config["caminhos"]["processed"]
    resultados_orig_dir = processed_dir / "resultados"
    out_dir = APP_DIR / "data" / "processed_oof" / "resultados"
    out_dir.mkdir(parents=True, exist_ok=True)

    config_mc = config["multicriterio"]
    w_finais, cr_ahp, w_n2 = calcular_ahp(config_mc)

    # Carregar bases
    df_mod = pd.read_parquet(processed_dir / "aphim_modelagem_v2.parquet")
    df_mod["cd_mun"] = df_mod["cd_mun"].astype(str).str.zfill(7)

    # Calcular índice de vulnerabilidade V usando a função do script 05 sem alterar data/processed/
    with tempfile.TemporaryDirectory() as tmp_dir:
        df_mod, _ = calcular_indice_vulnerabilidade(df_mod, w_n2, Path(tmp_dir))

    # Parte A: Previsões OOF no treino
    df_oof = gerar_previsoes_oof_treino(df_mod, out_dir)

    # Parte B: Classificação do teste com obs e oof
    logger.info("=== PARTE B: CLASSIFICAÇÃO ELECTRE TRI-B (obs vs oof) ===")
    df_treino = df_mod[df_mod["conjunto"] == "treino"].copy()
    df_teste = df_mod[df_mod["conjunto"] == "teste"].copy()

    df_preds_teste = pd.read_parquet(resultados_orig_dir / "features_v2_predicoes_teste.parquet")
    df_preds_teste["cd_mun"] = df_preds_teste["cd_mun"].astype(str).str.zfill(7)
    df_teste = df_teste.merge(
        df_preds_teste[["cd_mun", "mes_alvo", "pred_vencedor"]],
        on=["cd_mun", "mes_alvo"],
        how="left"
    )
    assert df_teste["pred_vencedor"].notna().all(), "Valores ausentes em pred_vencedor no teste."

    # Incorporar focos_floresta
    df_dano = pd.read_parquet(processed_dir / "focos_dano_municipio_mes.parquet", columns=["cd_mun", "mes", "focos_floresta"])
    df_dano["cd_mun"] = df_dano["cd_mun"].astype(str).str.zfill(7)
    df_teste = df_teste.merge(
        df_dano.rename(columns={"mes": "mes_alvo"}),
        on=["cd_mun", "mes_alvo"],
        how="left"
    )
    assert df_teste["focos_floresta"].notna().all(), "Valores ausentes em focos_floresta no teste."
    df_teste["ano"] = df_teste["mes_alvo"].str[:4].astype(int)

    # Construir ECDFs do treino
    ecdf_perigo_obs = criar_ecdf(np.sort(df_treino["y"].values.astype(float)))
    ecdf_perigo_oof = criar_ecdf(np.sort(df_oof["pred_oof"].values.astype(float)))
    ecdf_desmat = criar_ecdf(np.sort(df_treino["desmat_pct_area_prodes"].values.astype(float)))
    ecdf_floresta = criar_ecdf(np.sort(df_treino["pct_floresta"].values.astype(float)))
    ecdf_renda = criar_ecdf(np.sort(-df_treino["renda_pc"].values.astype(float)))

    # Parâmetros ELECTRE de config.yaml
    quantis_cfg = config_mc["electre"]["quantis_perfis"]
    limiar_q = float(config_mc["electre"]["limiar_q_percentil"])
    limiar_p = float(config_mc["electre"]["limiar_p_percentil"])
    lambda_cut = float(config_mc["electre"]["corte_lambda"])

    criterios = ["perigo", "desmat_pct_area_prodes", "pct_floresta", "renda_pc"]
    perfis = {k: (float(quantis_cfg[0]), float(quantis_cfg[1]), float(quantis_cfg[2])) for k in criterios}
    classes_info = [(2, "Critico", 4), (1, "Alto", 3), (0, "Moderado", 2)]

    # Calcular percentis para todas as linhas do teste
    p_perigo_obs = ecdf_perigo_obs(df_teste["pred_vencedor"].values.astype(float))
    p_perigo_oof = ecdf_perigo_oof(df_teste["pred_vencedor"].values.astype(float))
    p_desmat = ecdf_desmat(df_teste["desmat_pct_area_prodes"].values.astype(float))
    p_floresta = ecdf_floresta(df_teste["pct_floresta"].values.astype(float))
    p_renda = ecdf_renda(-df_teste["renda_pc"].values.astype(float))

    df_teste["p_perigo_obs"] = p_perigo_obs
    df_teste["p_desmat_obs"] = p_desmat
    df_teste["p_floresta_obs"] = p_floresta
    df_teste["p_renda_obs"] = p_renda

    df_teste["p_perigo_oof"] = p_perigo_oof
    df_teste["p_desmat_oof"] = p_desmat
    df_teste["p_floresta_oof"] = p_floresta
    df_teste["p_renda_oof"] = p_renda

    # Classificar ambas as versões usando classificar_alternativa_electre_tri_b do script 05
    classes_obs, ords_obs = [], []
    classes_oof, ords_oof = [], []

    for po, pf_oof, pd_v, pf_v, pr_v in zip(p_perigo_obs, p_perigo_oof, p_desmat, p_floresta, p_renda):
        c_obs, o_obs = classificar_alternativa_electre_tri_b(
            {"perigo": float(po), "desmat_pct_area_prodes": float(pd_v), "pct_floresta": float(pf_v), "renda_pc": float(pr_v)},
            w_finais, perfis, limiar_q, limiar_p, classes_info, lambda_cut
        )
        c_oof, o_oof = classificar_alternativa_electre_tri_b(
            {"perigo": float(pf_oof), "desmat_pct_area_prodes": float(pd_v), "pct_floresta": float(pf_v), "renda_pc": float(pr_v)},
            w_finais, perfis, limiar_q, limiar_p, classes_info, lambda_cut
        )
        classes_obs.append(c_obs)
        ords_obs.append(o_obs)
        classes_oof.append(c_oof)
        ords_oof.append(o_oof)

    df_teste["classe_obs"] = classes_obs
    df_teste["classe_obs_ord"] = ords_obs
    df_teste["classe_oof"] = classes_oof
    df_teste["classe_oof_ord"] = ords_oof

    # -------------------------------------------------------------------------
    # Checagem obrigatória 2: obs reproduz 100% de electre_classes_teste.parquet
    # -------------------------------------------------------------------------
    df_oficial = pd.read_parquet(resultados_orig_dir / "electre_classes_teste.parquet")
    df_oficial["cd_mun"] = df_oficial["cd_mun"].astype(str).str.zfill(7)
    df_cmp = df_teste[["cd_mun", "mes_alvo", "classe_obs"]].merge(
        df_oficial[["cd_mun", "mes_alvo", "classe"]],
        on=["cd_mun", "mes_alvo"],
        how="inner"
    )
    assert len(df_cmp) == len(df_oficial) == len(df_teste) == 3456
    n_iguais = int((df_cmp["classe_obs"] == df_cmp["classe"]).sum())
    pct_iguais = n_iguais / len(df_cmp) * 100.0
    logger.info(f"Checagem obrigatória 2 (obs vs oficial): {n_iguais}/{len(df_cmp)} iguais ({pct_iguais:.4f}%).")
    if n_iguais != len(df_cmp):
        msg = f"FALHA NA CHECAGEM OBRIGATÓRIA 2: obs reproduziu apenas {n_iguais}/{len(df_cmp)} classes ({pct_iguais:.2f}%)."
        logger.error(msg)
        raise ValueError(msg)
    logger.info("CHECAGEM OBRIGATÓRIA 2 APROVADA (100% de reprodução)!")

    # -------------------------------------------------------------------------
    # Calcular métricas para Checagem obrigatória 3
    # -------------------------------------------------------------------------
    dist_obs = df_teste["classe_obs"].value_counts(normalize=True) * 100.0
    dist_oof = df_teste["classe_oof"].value_counts(normalize=True) * 100.0
    pct_mudam = float((df_teste["classe_obs"] != df_teste["classe_oof"]).mean() * 100.0)

    df_hib_obs_m = calcular_captura15_mensal(df_teste, "classe_obs_ord", "pred_vencedor", usar_classe=True)
    df_hib_oof_m = calcular_captura15_mensal(df_teste, "classe_oof_ord", "pred_vencedor", usar_classe=True)
    df_per_m = calcular_captura15_mensal(df_teste, "classe_oof_ord", "pred_vencedor", usar_classe=False)

    cap_hib_obs_tot = float(df_hib_obs_m["captura_15"].mean() * 100.0)
    cap_hib_oof_tot = float(df_hib_oof_m["captura_15"].mean() * 100.0)
    cap_hib_obs_fl = float(df_hib_obs_m["captura_floresta_15"].mean() * 100.0)
    cap_hib_oof_fl = float(df_hib_oof_m["captura_floresta_15"].mean() * 100.0)

    # Moda anual e entropia normalizada
    moda_obs = calcular_moda_anual(df_teste, "classe_obs").rename("classe_obs")
    moda_oof = calcular_moda_anual(df_teste, "classe_oof").rename("classe_oof")
    df_moda = pd.concat([moda_obs, moda_oof], axis=1).reset_index().sort_values(["ano", "cd_mun"]).reset_index(drop=True)

    ent_obs_2024 = entropia_normalizada(df_moda[df_moda["ano"] == 2024]["classe_obs"])
    ent_oof_2024 = entropia_normalizada(df_moda[df_moda["ano"] == 2024]["classe_oof"])
    ent_obs_2025 = entropia_normalizada(df_moda[df_moda["ano"] == 2025]["classe_obs"])
    ent_oof_2025 = entropia_normalizada(df_moda[df_moda["ano"] == 2025]["classe_oof"])

    # Tabela de checagem obrigatória 3 (valores de referência)
    checagens_ref = [
        ("Baixo (%)", float(dist_obs.get("Baixo", 0.0)), float(dist_oof.get("Baixo", 0.0)), 51.2, 61.3),
        ("Moderado (%)", float(dist_obs.get("Moderado", 0.0)), float(dist_oof.get("Moderado", 0.0)), 35.9, 26.6),
        ("Alto (%)", float(dist_obs.get("Alto", 0.0)), float(dist_oof.get("Alto", 0.0)), 9.6, 8.8),
        ("Critico (%)", float(dist_obs.get("Critico", 0.0)), float(dist_oof.get("Critico", 0.0)), 3.4, 3.3),
        ("Municipio-meses que mudam de classe (%)", np.nan, pct_mudam, np.nan, 11.1),
        ("Captura@15 hibrido B, total (%)", cap_hib_obs_tot, cap_hib_oof_tot, 45.1, 45.3),
        ("Captura@15 hibrido B, fogo em floresta (%)", cap_hib_obs_fl, cap_hib_oof_fl, 47.5, 47.6),
        ("Entropia normalizada, moda anual 2024", ent_obs_2024, ent_oof_2024, 0.848, 0.808),
        ("Entropia normalizada, moda anual 2025", ent_obs_2025, ent_oof_2025, 0.849, 0.804),
    ]

    falhas_c3 = []
    print("\n" + "=" * 100)
    print("                     CHECAGEM OBRIGATÓRIA 3 — OBSERVADO vs REFERÊNCIA")
    print("=" * 100)
    for nome_m, v_obs, v_oof, ref_obs, ref_oof in checagens_ref:
        d_obs = abs(v_obs - ref_obs) if not (pd.isna(v_obs) or pd.isna(ref_obs)) else 0.0
        d_oof = abs(v_oof - ref_oof) if not (pd.isna(v_oof) or pd.isna(ref_oof)) else 0.0
        print(
            f"{nome_m:<44s} | obs={v_obs:7.3f} (ref {ref_obs:6.3f}, |d|={d_obs:.4f}) "
            f"| oof={v_oof:7.3f} (ref {ref_oof:6.3f}, |d|={d_oof:.4f})"
        )
        if d_obs > 0.10:
            falhas_c3.append(f"{nome_m} [obs]: obtido={v_obs:.4f}, ref={ref_obs:.4f}, |diff|={d_obs:.4f}")
        if d_oof > 0.10:
            falhas_c3.append(f"{nome_m} [oof]: obtido={v_oof:.4f}, ref={ref_oof:.4f}, |diff|={d_oof:.4f}")
    print("=" * 100 + "\n")

    if falhas_c3:
        msg = "FALHA NA CHECAGEM OBRIGATÓRIA 3 (> 0,1 de diferença):\n" + "\n".join(falhas_c3)
        logger.error(msg)
        raise ValueError(msg)
    logger.info("CHECAGEM OBRIGATÓRIA 3 APROVADA (todas as medidas dentro de |diff| <= 0,1)!")

    # Salvar saídas da Parte B
    cols_parquet = [
        "cd_mun", "mes_alvo", "classe_obs", "classe_oof",
        "p_perigo_obs", "p_desmat_obs", "p_floresta_obs", "p_renda_obs",
        "p_perigo_oof", "p_desmat_oof", "p_floresta_oof", "p_renda_oof",
        "pred_vencedor"
    ]
    out_classes_pq = out_dir / "electre_classes_teste_oof.parquet"
    df_teste[cols_parquet].to_parquet(out_classes_pq, index=False)
    logger.info(f"Arquivo electre_classes_teste_oof.parquet salvo em '{out_classes_pq}'.")

    df_resumo_csv = pd.DataFrame([
        {"medida": nome_m, "obs": v_obs, "oof": v_oof}
        for nome_m, v_obs, v_oof, _, _ in checagens_ref
    ])
    out_resumo_csv = out_dir / "electre_oof_resumo.csv"
    df_resumo_csv.to_csv(out_resumo_csv, index=False, encoding="utf-8")
    logger.info(f"Arquivo electre_oof_resumo.csv salvo em '{out_resumo_csv}'.")

    out_moda_csv = out_dir / "electre_oof_moda_anual.csv"
    df_moda.to_csv(out_moda_csv, index=False, encoding="utf-8")
    logger.info(f"Arquivo electre_oof_moda_anual.csv salvo em '{out_moda_csv}'.")

    # -------------------------------------------------------------------------
    # Parte C: H2 com a calibração nova (hibrido_oof_mensal.csv)
    # -------------------------------------------------------------------------
    logger.info("=== PARTE C: H2 COM CALIBRAÇÃO OOF (hibrido_oof_mensal.csv) ===")
    df_hib_oof_out = df_hib_oof_m.copy()
    df_hib_oof_out["metodo"] = "hibrido_B"
    df_per_out = df_per_m.copy()
    df_per_out["metodo"] = "perigo_isolado"

    df_hibrido_oof_mensal = pd.concat([df_hib_oof_out, df_per_out], ignore_index=True)[
        ["mes_alvo", "metodo", "captura_15", "captura_floresta_15"]
    ]
    out_hib_csv = out_dir / "hibrido_oof_mensal.csv"
    df_hibrido_oof_mensal.to_csv(out_hib_csv, index=False, encoding="utf-8")
    logger.info(f"Arquivo hibrido_oof_mensal.csv salvo em '{out_hib_csv}' ({len(df_hibrido_oof_mensal)} linhas).")

    # -------------------------------------------------------------------------
    # Parte E: Resumo em Markdown (calibracao_oof_resumo.md)
    # -------------------------------------------------------------------------
    logger.info("=== PARTE E: GERANDO calibracao_oof_resumo.md ===")
    sub_set24 = df_teste[df_teste["mes_alvo"] == "2024-09"].copy()
    top15_set24_obs = sub_set24.sort_values(
        by=["classe_obs_ord", "pred_vencedor", "cd_mun"], ascending=[False, False, True]
    ).head(15).reset_index(drop=True)
    top15_set24_oof = sub_set24.sort_values(
        by=["classe_oof_ord", "pred_vencedor", "cd_mun"], ascending=[False, False, True]
    ).head(15).reset_index(drop=True)

    coinc_set24 = len(set(top15_set24_obs["cd_mun"]) & set(top15_set24_oof["cd_mun"]))
    dt_total = time.time() - t_start

    linhas = [
        "# Classes de Risco ELECTRE Tri-B com Calibração OOF do Perigo (Etapa 20)",
        "",
        "Comparação das classes ELECTRE Tri-B no teste (2024–2025, 3.456 município-meses) entre a calibração oficial "
        "(`obs`, ECDF do `y` observado no treino) e a calibração fora da amostra (`oof`, ECDF das 5.184 previsões OOF "
        "do treino em 2021–2023). Pesos, perfis, limiares, atributos, hiperparâmetros e previsões de teste mantidos inalterados.",
        "",
        "## 1. Resultado das três checagens obrigatórias",
        "",
        f"1. **Checagem 1 (total de previsões OOF no treino):** **{fmt_br(len(df_oof), 0)}** previsões (144 municípios × 36 meses) — **APROVADA**.",
        f"2. **Checagem 2 (reprodução da versão `obs` vs oficial):** **{fmt_br(n_iguais, 0)} / {fmt_br(len(df_cmp), 0)}** ({fmt_br(pct_iguais, 2)}%) idênticas a `electre_classes_teste.parquet` — **APROVADA**.",
        "3. **Checagem 3 (medidas de referência, |diferença| ≤ 0,1):** todas as medidas aprovadas dentro da tolerância — **APROVADA**.",
        "",
        "## 2. Tabela `obs` × `oof` completa",
        "",
        "| Medida | `obs` | `oof` | Referência `obs` | Referência `oof` |",
        "|---|---:|---:|---:|---:|",
    ]
    for nome_m, v_obs, v_oof, ref_obs, ref_oof in checagens_ref:
        casas = 3 if "Entropia" in nome_m else 2
        casas_ref = 3 if "Entropia" in nome_m else 1
        linhas.append(
            f"| {nome_m} | {fmt_br(v_obs, casas)} | {fmt_br(v_oof, casas)} | "
            f"{fmt_br(ref_obs, casas_ref)} | {fmt_br(ref_oof, casas_ref)} |"
        )

    linhas.extend([
        "",
        f"## 3. Top-15 municípios de classe mais alta em setembro de 2024 (coincidência: **{coinc_set24} / 15**)",
        "",
        "| Pos. | `obs` — Município (`cd_mun`) | Classe `obs` | Prev. `obs` | `oof` — Município (`cd_mun`) | Classe `oof` | Prev. `oof` |",
        "|---:|---|---|---:|---|---|---:|",
    ])
    for i in range(15):
        ro = top15_set24_obs.iloc[i]
        rf = top15_set24_oof.iloc[i]
        linhas.append(
            f"| {i + 1} | {ro['nm_mun']} (`{ro['cd_mun']}`) | {ro['classe_obs']} | {fmt_br(ro['pred_vencedor'], 1)} | "
            f"{rf['nm_mun']} (`{rf['cd_mun']}`) | {rf['classe_oof']} | {fmt_br(rf['pred_vencedor'], 1)} |"
        )

    linhas.extend([
        "",
        "## 4. Tempo de execução",
        "",
        f"- Tempo total da Etapa 20: **{fmt_br(dt_total, 1)} s**",
        ""
    ])

    out_md = out_dir / "calibracao_oof_resumo.md"
    out_md.write_text("\n".join(linhas), encoding="utf-8")
    logger.info(f"Resumo salvo em '{out_md}'.")
    logger.info(f"=== ETAPA 20 CONCLUÍDA COM SUCESSO EM {dt_total:.1f}s ===")


if __name__ == "__main__":
    main()
