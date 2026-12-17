"""
Descriptive labels for model names. The original names are terse Japanese-English
abbreviations (sne_nude, mel_vest, ippanhei, nja_kat...); this table groups them by what
they are, for sorting the output into folders (category/label/model) and for the manifest.

Each rule is (regex matched against the whole model name, category, label). The first
rule that matches wins; a label may use the regex's groups ({1}, {2}...). Names that match
no rule are put in "other". Notes on where a rule comes from:
  [code]  the mgs_reversing decompilation's code for that character/object loads the model
          (e.g. okajima/wolf/ loads sniper and snp_cold, onoda/s04b/at.c, the "ArmsTech
          President" actor, loads shacho and ats_noc)
  [name]  the abbreviation itself (sne = sneaking suit Snake, mel = Meryl, lqd = Liquid...)
Fix or extend the table freely: it's only used for folder names and the manifest.
"""
import re

RULES = [
    # --- maps: NNx = stage sNNx / dNNx; _oN objects, _rN, _dN doors...
    (r"(\d\d[a-z])_d\d+\w*",            "maps",       "{1}"),    # doors [code: thing/door.c leaves]
    (r"(\d\d[a-z])(_\w*)?",              "maps",       "{1}"),
    (r"vr_\d\d[ns]|vr_\w+",              "maps",       "VR missions"),

    # --- characters
    (r"sne_\w+|sna_\w+|snake|sniksuit",  "characters", "Solid Snake"),        # [code] [name]
    (r"mel_\w+|meryl|low_lit",           "characters", "Meryl Silverburgh"),  # [code: meryl3 loads low_lit]
    (r"lqd_\w+|liquid",                  "characters", "Liquid Snake"),       # [code] [name]
    (r"rev_\w+|oce_\w+",                 "characters", "Revolver Ocelot"),    # [code: onoda/s04b/revolver.c]
    (r"psy_\w+|psycho|psysonic",         "characters", "Psycho Mantis"),      # [code: chara/psyco]
    (r"nja_\w+|njr_\w+|njatrans|katana", "characters", "Cyborg Ninja"),       # [code: animal/ninja]
    (r"snp_\w+|sniper|wlf_\w+",          "characters", "Sniper Wolf"),        # [code: okajima/wolf]
    (r"valcan|valpack\w*|val_\w+|barrel", "characters", "Vulcan Raven"),      # [code: okajima/valcan]
    (r"crow",                            "characters", "Vulcan Raven"),       # his crows [code]
    (r"otacom",                          "characters", "Otacon"),             # [code: chara/torture]
    (r"shacho\w*|ats_\w+",               "characters", "Kenneth Baker"),      # [code: ArmsTech President]
    (r"darpa",                           "characters", "DARPA Chief"),
    (r"johnny|joh_\w+",                  "characters", "Johnny Sasaki"),      # [code: chara/torture]
    (r"ippanhei|lowhei|lopryhei|low_109p|out_cold|out_c_m1|hindsold",
                                         "characters", "Genome Soldier"),     # [code: animal/zako, kojo/m1e1sold.c]
    (r"dog_low|wolfdog",                 "characters", "Wolf dog"),           # [code: okajima/dog]
    (r"caribou|k_caribo",                "characters", "Caribou"),

    # --- vehicles
    (r"mgrex\w*|rex_\w+|pit|pit_\w+",    "vehicles",   "Metal Gear REX"),     # [code: s17a mgrex.c]
    (r"hind\w*|m_hind|m_msil",           "vehicles",   "Hind D"),             # [code: kojo/hind.c]
    (r"m1e1\w*",                         "vehicles",   "M1 tank"),            # [code: kojo/m1e1.c]
    (r"jeep_\w+",                        "vehicles",   "Jeep"),
    (r"sub|sub_\w+|subup\w*",            "vehicles",   "Submarine"),

    # --- weapons & items the player uses [code: strcode.h]
    (r"socom2?|1_socom|famas|rifle|nikita|nik_mis|stinger|stn_\w+|grenade|can_gren|claymore|c4_bomb"
     r"|1_gun_gm|1_maga|1_bullet|gca_\w+",
                                         "weapons",    "Weapons"),
    (r"cb_box|box_\d+",                  "items",      "Cardboard boxes"),
    (r"cigar|bandana|goggles|2_ggl_v2|gas_mask|\d[a-z]?_msk|\d[a-z]?_mask|\d[a-z]?_rtion|\d[a-z]?_kchap"
     r"|\d[a-z]?_hanca|\w*_crd\d?|card_\w+|\d_key_\w+|\d[a-z]?_key_\w+|decoy|dec_\w+|t_bomb|bomb",
                                         "items",      "Items"),
]

# Motion archives (.oar): named after their character, often with a stage number
# (sne_07a = Snake in s07a, mel03ad = Meryl in d03a, enemy = the soldiers).
MOTION_RULES = [
    (r"sne\w*|sna\w*|snake",            "Solid Snake"),
    (r"mel\w*|meryl",                   "Meryl Silverburgh"),
    (r"lqd\w*|liquid",                  "Liquid Snake"),
    (r"rev\w*|oce\w*",                  "Revolver Ocelot"),
    (r"psy\w*",                         "Psycho Mantis"),
    (r"nja\w*|ninja",                   "Cyborg Ninja"),
    (r"snp\w*|sniper|wlf\w*",           "Sniper Wolf"),
    (r"val\w*|crow",                    "Vulcan Raven"),
    (r"ota\w*",                         "Otacon"),
    (r"shacho\w*|ats\w*",               "Kenneth Baker"),
    (r"joh\w*|johnny",                  "Johnny Sasaki"),
    (r"enemy|ene\w*",                   "Genome Soldier"),
    (r"wolfdog\w*|dog\w*",              "Wolf dog"),
    (r"mgrex\w*",                       "Metal Gear REX"),
]
_MOTION = [(re.compile(rx + r"$", re.I), lab) for rx, lab in MOTION_RULES]


def motion_label(name):
    """Character label of a motion archive name, or ""."""
    for rx, lab in _MOTION:
        if rx.match(name):
            return lab
    return ""


_COMPILED = [(re.compile(rx + r"$", re.I), cat, lab) for rx, cat, lab in RULES]


def label(name):
    """(category, label) of a model name; ("other", "") when no rule matches."""
    for rx, cat, lab in _COMPILED:
        m = rx.match(name)
        if m:
            groups = [g or "" for g in m.groups()]
            return cat, re.sub(r"\{(\d)\}", lambda k: groups[int(k.group(1)) - 1], lab)
    return "other", ""
