"""Testy hasha treści i łączenia grup przez union-find."""

from __future__ import annotations

from pathlib import Path

import pytest

from partb.data import dedup
from partb.data.lakh import MidiFile, normalize_key
from partb.data.settings import DataSettings, settings_from_dict
from tests.data.helpers import TrackSpec, drums, make_midi, melody, small_settings_dict


@pytest.fixture(scope="module")
def cfg() -> DataSettings:
    return settings_from_dict(small_settings_dict())


def _hash(data: bytes, cfg: DataSettings) -> str | None:
    return dedup.analyze_bytes(data, "0" * 64, cfg).content_hash


def test_hash_ignores_tpq_velocity_program_tracks_and_drums(cfg: DataSettings) -> None:
    base = melody(1)
    reference = _hash(make_midi(base), cfg)
    assert reference is not None
    half = len(base.notes) // 2
    split = (TrackSpec(base.notes[:half], program=40), TrackSpec(base.notes[half:], program=0))
    assert _hash(make_midi(base, tpq=96), cfg) == reference
    assert _hash(make_midi(TrackSpec(base.notes, program=33, velocity=20)), cfg) == reference
    assert _hash(make_midi(*split), cfg) == reference
    assert _hash(make_midi(base, drums()), cfg) == reference


def test_hash_sees_pitch_and_duration_changes(cfg: DataSettings) -> None:
    notes = melody(1).notes
    reference = _hash(make_midi(TrackSpec(notes)), cfg)
    onset, duration, pitch = notes[3]
    pitch_changed = (*notes[:3], (onset, duration, pitch + 1), *notes[4:])
    duration_changed = (*notes[:3], (onset, duration * 2, pitch), *notes[4:])
    assert _hash(make_midi(TrackSpec(pitch_changed)), cfg) != reference
    assert _hash(make_midi(TrackSpec(duration_changed)), cfg) != reference


def test_leading_silence_depends_on_setting(cfg: DataSettings) -> None:
    plain = make_midi(melody(1))
    shifted = make_midi(melody(1, offset_q=4.0))
    assert _hash(plain, cfg) == _hash(shifted, cfg)
    strict = settings_from_dict(small_settings_dict(dedup={"shift_to_first_onset": False}))
    assert _hash(plain, strict) != _hash(shifted, strict)


def test_analyze_reports_counts_and_end(cfg: DataSettings) -> None:
    info = dedup.analyze_bytes(make_midi(melody(1, 40), drums(8)), "ab" * 32, cfg)
    assert info.status == dedup.STATUS_OK
    assert info.sha256 == "ab" * 32
    assert info.n_notes == 40
    assert info.end_quarters == pytest.approx(20.0)
    assert info.error is None


def test_analyze_records_load_errors(cfg: DataSettings) -> None:
    info = dedup.analyze_bytes(b"to nie jest MIDI", "0" * 64, cfg)
    assert info.status == dedup.STATUS_LOAD_ERROR
    assert info.content_hash is None
    assert info.error is not None and "RuntimeError" in info.error


def test_analyze_marks_too_few_notes(cfg: DataSettings) -> None:
    info = dedup.analyze_bytes(make_midi(melody(1, 5)), "0" * 64, cfg)
    assert (info.status, info.n_notes, info.content_hash) == (dedup.STATUS_TOO_FEW_NOTES, 5, None)
    drum_only = dedup.analyze_bytes(make_midi(drums()), "0" * 64, cfg)
    assert (drum_only.status, drum_only.n_notes) == (dedup.STATUS_TOO_FEW_NOTES, 0)


def test_analyze_file_reads_path(tmp_path: Path, cfg: DataSettings) -> None:
    path = tmp_path / "song.mid"
    path.write_bytes(make_midi(melody(2)))
    assert dedup.analyze_file(path, "1" * 64, cfg) == dedup.analyze_bytes(path.read_bytes(), "1" * 64, cfg)


def test_content_info_round_trips_through_dict(cfg: DataSettings) -> None:
    info = dedup.analyze_bytes(make_midi(melody(3)), "2" * 64, cfg)
    assert dedup.ContentInfo.from_dict(info.to_dict()) == info


def _file(relpath: str, key: str, sha: str) -> MidiFile:
    artist, title = relpath.split("/")
    return MidiFile(artist=artist, title=title, relpath=relpath, sha256=sha, size_bytes=1, group_key=key)


def _info(sha: str, content: str | None) -> dedup.ContentInfo:
    status = dedup.STATUS_OK if content else dedup.STATUS_LOAD_ERROR
    return dedup.ContentInfo(sha, status, 100 if content else 0, 10.0, content, None if content else "x")


def test_group_files_merges_names_sharing_content() -> None:
    files = (
        _file("A/One.mid", "a/one", "s1"),
        _file("A/One.1.mid", "a/one", "s2"),
        _file("B/Copy.mid", "b/copy", "s3"),
        _file("C/Chain.mid", "c/chain", "s4"),
        _file("C/Chain.1.mid", "c/chain", "s5"),
        _file("D/Other.mid", "d/other", "s6"),
        _file("E/Broken.mid", "e/broken", "s7"),
        _file("F/Broken too.mid", "f/broken too", "s8"),
    )
    content = {
        "s1": _info("s1", "h1"),
        "s2": _info("s2", "h2"),
        "s3": _info("s3", "h1"),
        "s4": _info("s4", "h3"),
        "s5": _info("s5", "h2"),
        "s6": _info("s6", "h9"),
        "s7": _info("s7", None),
        "s8": _info("s8", None),
    }
    grouping = dedup.group_files(files, content, merge_aliases=True)
    assert (grouping.n_name_groups, grouping.n_after_content) == (6, 4)
    keys = [group.keys for group in grouping.groups]
    assert keys == [("a/one", "b/copy", "c/chain"), ("d/other",), ("e/broken",), ("f/broken too",)]
    first = grouping.groups[0]
    assert first.group_id == "g00000" and first.index == 0
    assert first.members == ("A/One.1.mid", "A/One.mid", "B/Copy.mid", "C/Chain.1.mid", "C/Chain.mid")
    assert grouping.merged == (("a/one", "b/copy", "c/chain"),)
    assert [group.group_id for group in grouping.groups] == ["g00000", "g00001", "g00002", "g00003"]


def test_group_files_requires_content_for_every_file() -> None:
    with pytest.raises(KeyError, match="s1"):
        dedup.group_files((_file("A/One.mid", "a/one", "s1"),), {}, merge_aliases=False)


def _named(artist: str, title: str, sha: str) -> MidiFile:
    key = f"{normalize_key(artist)}/{normalize_key(title)}"
    return MidiFile(
        artist=artist, title=title, relpath=f"{artist}/{title}.mid", sha256=sha, size_bytes=1, group_key=key
    )


@pytest.mark.parametrize(
    ("first", "second"),
    [
        (
            ("Jackson Michael", "I Just Can't Stop Loving You"),
            ("Michael Jackson", "I Just Can't Stop Loving You"),
        ),
        (("The Beatles", "Let It Be"), ("Beatles", "Let It Be")),
        (('"Weird Al" Yankovic', "Eat It"), ("Weird Al Yankovic", "Eat It")),
        (
            ("Michael Jackson", "Don't Stop 'Til You Get Enough"),
            ("Michael Jackson", "Dont Stop Til You Get Enough"),
        ),
        (("Guns N' Roses", "Sweet Child O' Mine"), ("Guns N' Roses", "Sweet Child O'Mine")),
        (("Steve Miller Band", "Rock 'n Me"), ("Steve Miller Band", "Rock'n Me")),
        (("Rossi Vasco", "Gli spari sopra (Celebrate)"), ("Vasco Rossi", "Gli spari sopra [intro video]")),
    ],
)
def test_alias_key_matches_name_variants(first: tuple[str, str], second: tuple[str, str]) -> None:
    assert dedup.alias_key(_named(*first, "s1")) == dedup.alias_key(_named(*second, "s2"))


@pytest.mark.parametrize(
    ("first", "second"),
    [
        (("Duran Duran", "Rio"), ("Duran", "Rio")),
        (("Alan Parsons", "Time"), ("The Alan Parsons Project", "Time")),
        (("Michael Jackson", "Love Me Do"), ("Michael Jackson", "Do Me Love")),
    ],
)
def test_alias_key_keeps_different_names_apart(first: tuple[str, str], second: tuple[str, str]) -> None:
    assert dedup.alias_key(_named(*first, "s1")) != dedup.alias_key(_named(*second, "s2"))


def test_alias_key_falls_back_when_nothing_is_left() -> None:
    assert dedup.alias_key(_named("The The", "!!!", "s1")) == "the the/!!!"
    assert dedup.alias_key(_named("Prince", "(Untitled)", "s1")) == "prince/untitled"


def test_group_files_merges_artist_aliases_only_when_enabled() -> None:
    files = (
        _named("Jackson Michael", "Song", "s1"),
        _named("Michael Jackson", "Song", "s2"),
        _named("Michael Jackson", "Other", "s3"),
    )
    content = {sha: _info(sha, f"h{sha}") for sha in ("s1", "s2", "s3")}
    off = dedup.group_files(files, content, merge_aliases=False)
    on = dedup.group_files(files, content, merge_aliases=True)
    assert (off.n_after_content, len(off.groups), off.merged) == (3, 3, ())
    assert (on.n_after_content, len(on.groups)) == (3, 2)
    assert on.merged == (("jackson michael/song", "michael jackson/song"),)
