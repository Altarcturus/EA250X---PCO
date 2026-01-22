import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from main.entity.ObfScenario import ObfScenario, ScenarioScore


class SimulationDisplay:
    def __init__(self) -> None:
        pass

    def display_scenario(self, folder):
        folder = Path(folder)
        first_json = next((p for p in folder.iterdir()
                          if p.is_file() and p.suffix == ".json"), None)

        if first_json is None:
            raise FileNotFoundError("No JSON file found for the scenario")

        scenario = ObfScenario.from_json(first_json)
        print(scenario.state)
        print(scenario.score)

    def display_kpis(self, folder):
        folder = Path(folder)
        first_csv = next((p for p in folder.iterdir()
                         if p.is_file() and p.suffix == ".csv"), None)

        if first_csv is None:
            raise FileNotFoundError("No CSV file found for the kpis")

        kpis = pd.read_csv(first_csv, index_col='id')
        print(kpis)
        print(kpis['Avg_noise_dist'])
        print(kpis['Avg_ctrs_dist'])
        kpis['kpis'] = kpis['Avg_ctrs_dist'] + kpis['Avg_noise_dist']/10
        kpis.plot(x='Capacity_Distance', y='kpis',
                  kind='scatter', s='Score')
        plt.show()

        kpis['kpis_Cat'] = np.floor(
            kpis['kpis']*1000)/1000

        # maxs = []
        # for _, group in kpis.groupby('kpis_Cat'):
        #     maxs.append(group.max().Capacity_Distance)
        # plt.plot(range(0, len(maxs)), maxs)
        # plt.show()

        avgs = []
        for _, group in kpis.groupby('kpis_Cat'):
            avgs.append(group.mean().Capacity_Distance)
        plt.plot(sorted(kpis['kpis_Cat'].unique()), avgs)
        plt.show()

        kpis['new_score'] = kpis['Obf_Mag'] * \
            np.exp(- ScenarioScore.get_coeff() * np.sqrt(kpis['OIC']))
        # kpis.plot(x='new_score', y='Score',
        #           kind='scatter', s='Capacity_Distance')
        plt.scatter(kpis['new_score']/kpis['Obf_Mag'],
                    kpis['Score']/kpis['Obf_Mag'], marker='+')
        plt.xlabel('KPI Score')
        plt.ylabel('Capacitive Score')
        plt.show()

        # plt.scatter(range(0, len(kpis['new_score'])),
        #             kpis['new_score'], marker='+', c='red')

        plt.scatter(range(0, len(kpis['Score'])), kpis['Score'], marker='+')
        plt.show()

    def display_col(self, folder, name: str):
        folder = Path(folder)
        first_csv = next((p for p in folder.iterdir()
                         if p.is_file() and p.suffix == ".csv"), None)

        if first_csv is None:
            raise FileNotFoundError("No CSV file found for the kpis")

        kpis = pd.read_csv(first_csv, index_col='id')
        plt.scatter(kpis[name], kpis['Capacity_Distance'])
        plt.xlabel(name)
        plt.ylabel('Capacity_Distance')
        plt.show()

    def test_display(self, folder):
        folder = Path(folder)
        first_csv = next((p for p in folder.iterdir()
                         if p.is_file() and p.suffix == ".csv"), None)

        if first_csv is None:
            raise FileNotFoundError("No CSV file found for the kpis")

        kpis = pd.read_csv(first_csv, index_col='id')
        kpis['kpis'] = kpis['Avg_ctrs_dist'] + kpis['Avg_noise_dist']/100
        kpis['Log_m'] = np.exp(ScenarioScore.get_coeff()*(np.sqrt(kpis['kpis']) -
                                                          np.sqrt(kpis['Capacity_Distance'])))
        plt.scatter(range(0, len(kpis['Log_m'])), kpis['Log_m'], marker='+')
        plt.show()

        kpis['Div_Scores'] = kpis['Score'] / \
            (kpis['Obf_Mag']*np.exp(-ScenarioScore.get_coeff()*np.sqrt(kpis['kpis'])))
        plt.scatter(range(0, len(kpis['Div_Scores'])),
                    kpis['Div_Scores'], marker='+')
        plt.show()
