from ultralytics import YOLO
import cv2
from collections import Counter
from dataclasses import dataclass
from .IdentityManager import IdentityManager

@dataclass
class Event:
    action: str
    start_time: float
    end_time: float
    last_detection_time: float
    detection_count: int
    max_confidence: float
    fighter_id: str | None


def get_iou(box1, box2):
    x1, y1, x2, y2 = box1
    x3, y3, x4, y4 = box2

    ix1 = max(x1, x3)
    iy1 = max(y1, y3)
    ix2 = min(x2, x4)
    iy2 = min(y2, y4)

    w = max(0, ix2 - ix1)
    h = max(0, iy2 - iy1)

    intersection = w * h
    union = (
        (x2 - x1) * (y2 - y1)
        + (x4 - x3) * (y4 - y3)
        - intersection
    )

    return intersection / union if union > 0 else 0.0


ACTION_MODEL_PATH = "external/mma-action-yolo/best.pt"
POSE_MODEL_PATH = "yolo11n-pose.pt"
TRACKER_PATH = "src/bytetrack_custom.yaml"

EVENT_THRESHOLD = 0.4
IOU_THRESHOLD = 0.1
FRAME_INTERVAL = 1

CONF_THRESHOLD = {
    "punch": 0.30,
    "kick": 0.10,
    "grappling": 0.30,
}

def process_video(video_path, preview_callback=None):
    action_model = YOLO(ACTION_MODEL_PATH)
    pose_model = YOLO(POSE_MODEL_PATH)
    identity_manager = IdentityManager()

    print("Model classes:", action_model.names)

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise Exception("Could not open video")

    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        raise Exception("Invalid video FPS")

    frame_index = 0
    events = []
    current_events = {}

    while True:
        success, frame = cap.read()

        if not success:
            break

        timestamp = frame_index / fps

        # Action detection
        action_results = action_model(
            frame,
            conf=0.08,
            verbose=False
        )
        action_result = action_results[0]

        # Person detection and tracking
        pose_results = pose_model.track(
            frame,
            persist=True,
            tracker=TRACKER_PATH,
            verbose=False
        )
        pose_result = pose_results[0]
        annotated_frame = action_result.plot()

        track_ids = None
        person_boxes = None
        fighter_assignments = {}

        if pose_result.boxes.id is not None:
            track_ids = pose_result.boxes.id.int().cpu().numpy()
            person_boxes = pose_result.boxes.xyxy.cpu().numpy()

            fighter_assignments = identity_manager.update(
                frame,
                track_ids,
                person_boxes
            )

        if track_ids is not None:

            for track_id, box in zip(track_ids, person_boxes):
                x1,y1,x2,y2 = map(int, box)
                label = fighter_assignments.get(int(track_id), "?")
                cv2.rectangle(annotated_frame, (x1,y1),(x2,y2), (0,255,0), 2)
                cv2.putText(annotated_frame, f"Fighter {label}", (x1, max(y1-10, 20)), cv2.FONT_HERSHEY_COMPLEX, 0.7, (0,255,0), 2)

        # Close expired events
        for event_key, event in list(current_events.items()):
            if timestamp - event.last_detection_time > EVENT_THRESHOLD:
                event.end_time = event.last_detection_time
                events.append(event)
                del current_events[event_key]

        if action_result.boxes is not None:
            for action_box in action_result.boxes:

                class_id = int(action_box.cls.item())
                confidence = float(action_box.conf.item())
                action = action_model.names[class_id]

                if action not in CONF_THRESHOLD:
                    continue

                if confidence < CONF_THRESHOLD[action]:
                    continue

                # Match action detection to a tracked person
                fighter_id = None

                if track_ids is not None and len(track_ids) > 0:

                    action_coords = action_box.xyxy[0].cpu().numpy()

                    pairs = [
                        (
                            int(track_id),
                            get_iou(action_coords, person_box)
                        )
                        for track_id, person_box in zip(
                            track_ids,
                            person_boxes
                        )
                    ]

                    if pairs:
                        best_track_id, best_iou = max(
                            pairs,
                            key=lambda x: x[1]
                        )

                        if best_iou >= IOU_THRESHOLD:
                            fighter_id = fighter_assignments.get(
                                best_track_id
                            )



                # Temporal event grouping
                event_key = (action, fighter_id)

                if event_key not in current_events:
                    current_events[event_key] = Event(
                        action=action,
                        start_time=timestamp,
                        end_time=timestamp,
                        last_detection_time=timestamp,
                        detection_count=1,
                        max_confidence=confidence,
                        fighter_id=fighter_id
                    )

                else:
                    event = current_events[event_key]

                    if (
                        timestamp - event.last_detection_time
                        < EVENT_THRESHOLD
                    ):
                        event.last_detection_time = timestamp
                        event.end_time = timestamp
                        event.detection_count += 1
                        event.max_confidence = max(
                            event.max_confidence,
                            confidence
                        )

                    else:
                        events.append(event)

                        current_events[event_key] = Event(
                            action=action,
                            start_time=timestamp,
                            end_time=timestamp,
                            last_detection_time=timestamp,
                            detection_count=1,
                            max_confidence=confidence,
                            fighter_id=fighter_id
                        )
        frame_index += 1

        if preview_callback is not None and frame_index % FRAME_INTERVAL == 0:
            preview_callback(annotated_frame, timestamp)

    # Flush remaining events
    for event in current_events.values():
        events.append(event)

    cap.release()

    # Sort and print results
    events.sort(key=lambda event: event.start_time)

    summary = {}

    for fighter in ("A", "B", None):
        fighter_events = [
            event for event in events
            if event.fighter_id == fighter
        ] 

        counts = Counter(event.action for event in fighter_events)
        label = fighter if fighter is not None else "Unknown"
        summary[label] = {
            "punches": counts["punch"],
            "kicks": counts["kick"],
            "grappling": counts["grappling"],
            "total": len(fighter_events)
        }

    return events, summary



if __name__ == "__main__":
    print("Starting pipeline....", flush=True)
    events, summary = process_video("data/raw/sparring-01.mp4")
    print("\nPipeline processing complete")
    print(summary)
