import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from entity.ObfScenario import ObfScenario, ScenarioScore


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
            np.exp(- ScenarioScore.get_coeff() *
                   np.sqrt(kpis['KPIs_Distance']))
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
        plt.scatter(kpis[name], kpis['Capacity_Distance'], marker='+')
        plt.xlabel(f"Proxy: Approximation Distance")
        plt.ylabel('Capacitive Distance')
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

    def display_evo(self, folder, name: str):
        folder = Path(folder)
        first_csv = next((p for p in folder.iterdir()
                         if p.is_file() and p.suffix == ".csv"), None)

        if first_csv is None:
            raise FileNotFoundError("No CSV file found for the kpis")

        kpis = pd.read_csv(first_csv, index_col='id').reset_index()
        kpis[f'rolling_{name}'] = kpis[name].rolling(
            window=10, center=True).mean()
        plt.plot(kpis.index, kpis[f'rolling_{name}'])
        plt.ylabel(name)
        plt.xlabel('Iterations')
        plt.show()

    def display_cat(self, folder, name='kpis'):
        folder = Path(folder)
        first_csv = next((p for p in folder.iterdir()
                         if p.is_file() and p.suffix == ".csv"), None)

        if first_csv is None:
            raise FileNotFoundError("No CSV file found for the kpis")

        kpis = pd.read_csv(first_csv, index_col='id')

        x = kpis[name]
        y = kpis['Capacity_Distance']

        n_bins = 50
        _, edges = np.histogram(x, bins=n_bins)

        # Assign each y to its x-bin and compute mean y per bin
        bin_idx = np.digitize(x, edges[:-1]) - 1  # bin indices [0, n_bins-1]
        bin_vals = [np.max(y[bin_idx == i]) for i in range(n_bins)]

        # Plot as bars (bin centers for x-positions)
        bin_centers = (edges[:-1] + edges[1:]) / 2
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.bar(bin_centers, bin_vals, width=np.diff(
            edges), alpha=0.7, edgecolor='black')
        ax.set_xlabel(f'Approximation Distance')
        ax.set_ylabel('Max capacitive distance per bin')
        # ax.set_title(f'Mean y over {n_bins} x-bins')

        plt.tight_layout()
        plt.show()

        # print(avgs)
        # plt.bar(sorted(kpis[f'{name}_Cat'].unique()), avgs, width=0.0001)
        # plt.show()

    def display_score_cat(self, folder):
        folder = Path(folder)
        first_csv = next((p for p in folder.iterdir()
                         if p.is_file() and p.suffix == ".csv"), None)

        if first_csv is None:
            raise FileNotFoundError("No CSV file found for the kpis")

        kpis = pd.read_csv(first_csv, index_col='id')

        x = kpis['Obf_Mag']*np.exp(- ScenarioScore.get_coeff() *
                                   np.sqrt(kpis['KPIs_Distance']))
        y = kpis['Score']

        n_bins = 50
        _, edges = np.histogram(x, bins=n_bins)

        # Assign each y to its x-bin and compute mean y per bin
        bin_idx = np.digitize(x, edges[:-1]) - 1  # bin indices [0, n_bins-1]
        bin_means = [np.mean(y[bin_idx == i]) for i in range(n_bins)]

        # Plot as bars (bin centers for x-positions)
        bin_centers = (edges[:-1] + edges[1:]) / 2
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.bar(bin_centers, bin_means, width=np.diff(
            edges), alpha=0.7, edgecolor='black')
        ax.set_xlabel(f'Proxy Score')
        ax.set_ylabel('Mean capacitive score per bin')
        # ax.set_title(f'Mean y over {n_bins} x-bins')

        plt.tight_layout()
        plt.show()
