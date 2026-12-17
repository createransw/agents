"""Необязательный экспорт выводов HermiT для SPARQL вне Protégé."""
from pathlib import Path

from owlready2 import World, sync_reasoner


def main():
    folder = Path(__file__).resolve().parents[1] / "anthology"
    world = World()
    catalog = world.get_ontology((folder / "catalog.owl").as_uri()).load()
    with catalog:
        sync_reasoner([catalog], infer_property_values=True, debug=0)

    output = folder / "inferred.owl"
    catalog.save(file=str(output), format="rdfxml")
    for kind in (catalog.TubeAmplifier, catalog.TransistorAmplifier, catalog.HybridAmplifier):
        print(kind.label[0], ":", ", ".join(sorted(x.name for x in kind.instances())) or "—")
    print("Совместимых пар по интерфейсу:", len(list(catalog.compatibleWith.get_relations())))
    print(output)


if __name__ == "__main__":
    main()
