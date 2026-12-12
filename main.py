from mppde.graph import build_graph


if __name__ == "__main__":
    senders, receivers, rel_pos = build_graph(n=5, k=2, L=1.)
    print(f"senders:, {senders}, receivers: {receivers}, rel_pos: {rel_pos}")
