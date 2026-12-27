"""Synthetic MVNX files for tests."""

from xml.etree import ElementTree


def write_mvnx(path, start):
    """Write a minimal MVNX file with one segment, sensor and joint, sampled at 2 Hz for 40 s."""
    # number of values per frame, in the order in which the parser expects the channels
    n_values = [4, 3, 3, 3, 3, 3, 4, 3, 3, 4, 3, 3, 3, 3, 9]
    root = ElementTree.Element("mvnx")
    ElementTree.SubElement(root, "mvn", version="1", build="1")
    ElementTree.SubElement(root, "comment")
    subject = ElementTree.SubElement(
        root,
        "subject",
        label="synthetic",
        frameRate="2",
        segmentCount="1",
        recDateMSecsSinceEpoch=str(int(start.timestamp() * 1000)),
        configuration="",
        userScenario="",
    )
    ElementTree.SubElement(root, "securityCode", code="")
    ElementTree.SubElement(subject, "comment")
    ElementTree.SubElement(ElementTree.SubElement(subject, "segments"), "segment", id="1", label="Pelvis")
    ElementTree.SubElement(ElementTree.SubElement(subject, "sensors"), "sensor", label="Pelvis")
    joint = ElementTree.SubElement(ElementTree.SubElement(subject, "joints"), "joint", label="jL5S1")
    for name in ("connector1", "connector2"):
        ElementTree.SubElement(joint, name).text = "Pelvis"
    for name in ("ergonomicJointAngles", "footContactDefinition"):
        ElementTree.SubElement(subject, name)
    frames = ElementTree.SubElement(subject, "frames")
    for _ in range(3):  # the parser skips the calibration poses
        ElementTree.SubElement(frames, "frame")
    for i in range(80):
        frame = ElementTree.SubElement(frames, "frame", time=str(i * 500), index=str(i), tc="", ms="")
        for channel, n in enumerate(n_values):
            # every value encodes its position: 100 * channel + component + frame / 100
            values = [str(100 * channel + component + i / 100) for component in range(n)]
            ElementTree.SubElement(frame, "channel").text = " ".join(values)
    path.parent.mkdir(parents=True, exist_ok=True)
    ElementTree.ElementTree(root).write(path)
