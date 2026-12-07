"""Small runnable standalone example; no network or external corpus required."""

from langlet import LangLet, LangLetModel, Packet, analyze, build_forest, synthesize

codec = LangLet()
original = "These cats run.\nThis cat runs."
packet = codec.encode(original)
reconstructed = codec.decode_text(Packet.from_bytes(packet.to_bytes()))
assert reconstructed == original

model = LangLetModel.starter()
forest = build_forest(["DET", "NOUN", "VERB"], model)
coeffs = analyze(["Plur", "Plur", "Plur"], forest)
assert synthesize(coeffs, forest) == ["Plur", "Plur", "Plur"]
assert all(all(abs(x) < 1e-12 for x in detail) for detail in coeffs.detail)

print("Round-trip complete. Forest edges:", len(forest.edges))
