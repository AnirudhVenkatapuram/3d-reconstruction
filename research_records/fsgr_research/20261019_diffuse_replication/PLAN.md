# Fixed diffuse-footprint replication

Seeds vary continuation camera order, not the base training. One fixed base per scene. t02 seed42 is reused discovery evidence; t04 is an independent scene.

Frozen candidate and settings. Validation only; test reporting only. Original train/eval overlaps retained.

Per scene, mean candidate validation DS <=1.01 times the strongest mean reference and >=95% of its improvement over frozen base; >=80% improving validation views and no regression >5%+.001 in every seed. Report all paired differences and leave-one-view-out sensitivity. No significance claim from three seeds.

Reduced active variables do not imply scene compression, measured speedup, or architectural novelty.

Three branches per scene/seed: full native59, position-fixed56 and candidate7. Original Adam moments, rates, objectives and fixed background; no additional feature teacher. At most15 new GPU training jobs plus one t04 provenance/baseline audit, each capped at10min.
