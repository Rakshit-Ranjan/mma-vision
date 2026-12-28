import cv2
import numpy as np


class IdentityManager:
    def __init__(
        self,
        match_threshold=0.55,
        ambiguity_margin=0.08,
        max_fallback_frames=8
    ):
        self.match_threshold = match_threshold
        self.ambiguity_margin = ambiguity_margin
        self.max_fallback_frames = max_fallback_frames

        self.initialized = False
        self.prototypes = {
            "A": None,
            "B": None
        }

        # track_id -> {"label": "A"/"B", "last_seen": frame_number}
        self.previous_assignments = {}

        self.frame_number = 0

    # --------------------------------------------------
    # Appearance descriptor
    # --------------------------------------------------

    def get_descriptor(self, frame, box):
        x1, y1, x2, y2 = map(int, box)

        h, w = frame.shape[:2]

        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(w, x2)
        y2 = min(h, y2)

        person = frame[y1:y2, x1:x2]

        if person.size == 0:
            return None

        # Focus on the lower-body / shorts region
        crop_start = int(person.shape[0] * 0.50)
        crop_end = int(person.shape[0] * 0.85)

        shorts = person[crop_start:crop_end, :]

        if shorts.size == 0:
            return None

        hsv = cv2.cvtColor(shorts, cv2.COLOR_BGR2HSV)

        histogram = cv2.calcHist(
            [hsv],
            [0, 1],
            None,
            [16, 16],
            [0, 180, 0, 256]
        )

        cv2.normalize(
            histogram,
            histogram,
            alpha=1,
            norm_type=cv2.NORM_L1
        )

        return histogram.reshape(-1, 1).astype(np.float32)

    # --------------------------------------------------
    # Histogram distance
    # --------------------------------------------------

    def get_distance(self, descriptor1, descriptor2):

        if descriptor1 is None or descriptor2 is None:
            return float("inf")

        descriptor1 = np.asarray(
            descriptor1,
            dtype=np.float32
        ).reshape(-1, 1)

        descriptor2 = np.asarray(
            descriptor2,
            dtype=np.float32
        ).reshape(-1, 1)

        if descriptor1.size != 256 or descriptor2.size != 256:
            return float("inf")

        return cv2.compareHist(
            descriptor1,
            descriptor2,
            cv2.HISTCMP_BHATTACHARYYA
        )

    # --------------------------------------------------
    # Initial fighter identification
    # --------------------------------------------------

    def initialize(self, frame, track_ids, boxes):

        candidates = []

        for track_id, box in zip(track_ids, boxes):

            x1, y1, x2, y2 = box

            area = (x2 - x1) * (y2 - y1)

            descriptor = self.get_descriptor(frame, box)

            if descriptor is None:
                continue

            if descriptor.size != 256:
                continue

            candidates.append({
                "track_id": int(track_id),
                "center_x": (x1 + x2) / 2,
                "area": area,
                "descriptor": descriptor
            })

        if len(candidates) < 2:
            return

        # Select the two largest detected people
        candidates.sort(
            key=lambda item: item["area"],
            reverse=True
        )

        fighters = candidates[:2]

        # Initially assign left fighter = A, right fighter = B
        fighters.sort(
            key=lambda item: item["center_x"]
        )

        for label, fighter in zip(("A", "B"), fighters):

            self.prototypes[label] = (
                fighter["descriptor"].copy()
            )

            self.previous_assignments[fighter["track_id"]] = {
                "label": label,
                "last_seen": self.frame_number
            }

        self.initialized = True

        print("Identity initialized:")
        print("Fighter A and Fighter B appearance profiles stored.")

    # --------------------------------------------------
    # Temporal fallback
    # --------------------------------------------------

    def get_fallback_assignments(self, candidates):

        fallback_candidates = []

        for candidate in candidates:

            track_id = candidate["track_id"]

            previous = self.previous_assignments.get(track_id)

            if previous is None:
                continue

            frames_since_seen = (
                self.frame_number - previous["last_seen"]
            )

            # Do not trust old track assignments indefinitely
            if frames_since_seen > self.max_fallback_frames:
                continue

            label = previous["label"]

            # Check whether appearance is still reasonably
            # consistent with the previous identity.
            distance = self.get_distance(
                candidate["descriptor"],
                self.prototypes[label]
            )

            if distance > self.match_threshold:
                continue

            fallback_candidates.append({
                "track_id": track_id,
                "label": label,
                "distance": distance
            })

        # A and B must remain unique.
        # If two tracks claim the same identity, reject that identity.
        assignments = {}

        for label in ("A", "B"):

            matching = [
                item for item in fallback_candidates
                if item["label"] == label
            ]

            if len(matching) == 1:
                assignments[matching[0]["track_id"]] = label

        return assignments

    # --------------------------------------------------
    # Main update function
    # --------------------------------------------------

    def update(self, frame, track_ids, boxes):

        self.frame_number += 1

        if track_ids is None or len(track_ids) < 2:
            return {}

        if not self.initialized:

            self.initialize(frame, track_ids, boxes)

            if not self.initialized:
                return {}

        candidates = []

        for track_id, box in zip(track_ids, boxes):

            descriptor = self.get_descriptor(frame, box)

            if descriptor is None:
                continue

            x1, y1, x2, y2 = box

            candidates.append({
                "track_id": int(track_id),
                "center_x": (x1 + x2) / 2,
                "area": (x2 - x1) * (y2 - y1),
                "descriptor": descriptor
            })

        if len(candidates) < 2:
            return {}

        # Use the two largest detected people
        candidates.sort(
            key=lambda item: item["area"],
            reverse=True
        )

        first, second = candidates[:2]

        d1 = first["descriptor"]
        d2 = second["descriptor"]

        # Compare both possible A/B assignments
        cost_ab = (
            self.get_distance(d1, self.prototypes["A"])
            + self.get_distance(d2, self.prototypes["B"])
        )

        cost_ba = (
            self.get_distance(d1, self.prototypes["B"])
            + self.get_distance(d2, self.prototypes["A"])
        )

        if cost_ab < cost_ba:

            assignments = {
                first["track_id"]: "A",
                second["track_id"]: "B"
            }

            best_cost = cost_ab
            alternative_cost = cost_ba

        else:

            assignments = {
                first["track_id"]: "B",
                second["track_id"]: "A"
            }

            best_cost = cost_ba
            alternative_cost = cost_ab

        average_best_cost = best_cost / 2

        average_margin = (
            alternative_cost - best_cost
        ) / 2

        # ----------------------------------------------
        # Case 1: Confident appearance assignment
        # ----------------------------------------------

        if (
            average_best_cost <= self.match_threshold
            and average_margin >= self.ambiguity_margin
        ):

            for track_id, label in assignments.items():

                self.previous_assignments[track_id] = {
                    "label": label,
                    "last_seen": self.frame_number
                }

            return assignments

        # ----------------------------------------------
        # Case 2: Appearance is ambiguous
        # Try short-term temporal fallback
        # ----------------------------------------------

        fallback_assignments = self.get_fallback_assignments(
            [first, second]
        )

        if fallback_assignments:
            for track_id, label in fallback_assignments.items():

                self.previous_assignments[track_id] = {
                    "label": label,
                    "last_seen": self.frame_number
                }

        return fallback_assignments