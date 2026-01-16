from BeamSearcher import BeamSearch


def main():
    for s in range(1):
        searcher = BeamSearch.read_json(
            f"data/params/search_params_5.json")
        res = searcher.search()
        searcher.save(f"data/results/sim_5", res)


if __name__ == '__main__':
    main()
