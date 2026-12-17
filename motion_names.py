"""
Names of motions, by archive and motion number, where the game's code tells what they are
(from the mgs_reversing decompilation). Animations get "<archive>_<number>_<name>"; motions
not listed keep "<archive>_<number>".

  snake  Snake's main motions (archive OAR_SNAKE): the motion-number constants of
         chara/snake/sna_init.c (fig = bare-handed, socom / famas / nik(ita) / c4 / clay(more)
         = holding that weapon, caution = back against a wall, squat = crouched, crouch =
         lying flat, trans = going from one stance to another)
  enemy  the Genome Soldiers' motions (archive OAR_ENEMY, also used by Meryl in disguise):
         short names for the descriptions in enemy/enemy.h

Add more archives freely: it's only used for animation names.
"""

MOTION_NAMES = {
    "snake": {
        0: "stand2_socom", 1: "stand2_famas", 2: "stand1_fig", 3: "stand_p", 5: "set_up_famas",
        6: "stand2_fig", 10: "run_socom", 12: "run_fig", 15: "squat_socom", 16: "squat_fig",
        20: "crouch_trans", 21: "squat_trans", 22: "crouch_socom", 25: "caution1", 26: "caution_fig",
        31: "squat_caution", 40: "caution_punch_r", 41: "caution_punch_l", 43: "caution_c4",
        53: "squat_caution_c4", 76: "stand_nik", 78: "squat_nik", 84: "stand_trans", 85: "crouch_nik",
        87: "squat_caution_nik", 88: "cau_punch_r_fig", 89: "cau_punch_l_fig", 90: "stand_c4",
        95: "stand_clay", 99: "squat_clay", 100: "crouch_clay", 102: "squat_caution_clay",
        129: "squat_caution_fig",
    },
    "enemy": {
        1: "walk_gun", 2: "run_gun", 3: "aim", 4: "fire", 5: "aim_crouched", 6: "fire_crouched",
        8: "gun_strike", 9: "look_right", 10: "look_left", 11: "look_down", 12: "crouch_look",
        13: "crouch_look_right", 14: "look_up", 15: "hit_front", 16: "hit_back", 19: "stretch",
        20: "doze_standing", 21: "wake_up", 22: "radio", 23: "rub_neck", 24: "sneeze",
        25: "i_pose", 26: "i_pose2", 27: "held", 28: "held_before_neck_snap",
        29: "neck_snap_fall", 30: "fall", 31: "thrown", 32: "shield_eyes", 33: "held_struggle",
        34: "fall_fast", 35: "knocked_back", 36: "knocked_forward", 37: "neck_snap_fall_forward",
        38: "fall_convulse", 39: "lie_stomach", 40: "lie_back", 41: "lie_face_down",
        42: "fall_forward_get_up", 43: "fall_back_get_up", 44: "startled_get_up_face_down",
        45: "startled_get_up_back", 46: "knocked_down_stomach", 47: "knocked_down_back",
        48: "dragged_held", 49: "lie_back2", 50: "lie_face_down2", 51: "fall_forward_get_up2",
    },
}


def motion_name(archive, index):
    """Animation name of motion `index` of an archive."""
    sub = MOTION_NAMES.get(archive, {}).get(index)
    return "%s_%02d_%s" % (archive, index, sub) if sub else "%s_%02d" % (archive, index)
