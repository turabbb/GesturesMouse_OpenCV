import math

LEFT_CLICK_THRESHOLD = 0.04
RIGHT_CLICK_THRESHOLD = 0.04
SCROLL_THRESHOLD = 0.01

def calculate_distance(landmark1, landmark2):
    """Calculates Euclidean distance between two 3D landmarks."""
    return math.sqrt((landmark1.x - landmark2.x)**2 + 
                     (landmark1.y - landmark2.y)**2 + 
                     (landmark1.z - landmark2.z)**2)

def is_open_palm(hand_landmarks):
    """Checks if the hand is in an open palm gesture."""
    
    finger_tips = [8, 12, 16, 20] 
    mcp_joints = [5, 9, 13, 17] 
    
    for i in range(4):
        tip = hand_landmarks.landmark[finger_tips[i]]
        mcp = hand_landmarks.landmark[mcp_joints[i]]
        if tip.y > mcp.y: 
            return False

    thumb_tip = hand_landmarks.landmark[4]
    thumb_base = hand_landmarks.landmark[2]
    if thumb_tip.y > thumb_base.y:
        return False
        
    return True