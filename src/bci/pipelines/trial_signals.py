from dataclasses import dataclass, replace

import numpy as np

from src.bci.data import (
    load_bci_competition_iv_2a_session,
    load_bci_competition_iv_2b_session,
)


@dataclass(frozen=True)
class PreparedTrialSignals:
    development: object
    evaluation: object

    @property
    def training(self):
        return self.development.training

    @property
    def validation(self):
        return self.development.validation


def prepare_trial_signals(
    dataset,
    subject,
    data_2a,
    labels_2a,
    data_2b,
    labels_2b,
    seed=42,
):
    if dataset == "2a":
        from src.bci.datasets.dataset2a import (
            extract_dataset_2a_trials,
            split_dataset_2a_session1,
        )
        from src.bci.datasets.dataset2a.evaluation_labels import (
            load_dataset_2a_evaluation_labels,
            resolve_dataset_2a_evaluation_label_path,
        )

        if labels_2a is None:
            raise ValueError("Official 2A evaluation labels required.")

        training = extract_dataset_2a_trials(
            load_bci_competition_iv_2a_session(
                data_2a, subject, "T"
            )
        )

        label_path = resolve_dataset_2a_evaluation_label_path(
            subject,
            data_directory=data_2a,
            labels_directory=labels_2a,
        )

        evaluation = extract_dataset_2a_trials(
            load_bci_competition_iv_2a_session(
                data_2a, subject, "E"
            ),
            evaluation_labels=load_dataset_2a_evaluation_labels(
                label_path
            ),
        )

        development = split_dataset_2a_session1(
            training,
            random_state=seed,
        )

        return PreparedTrialSignals(
            development=development,
            evaluation=evaluation,
        )

    if dataset != "2b":
        raise ValueError("Expected dataset '2a' or '2b'.")

    from src.bci.datasets.dataset2b import (
        extract_dataset_2b_trials,
        prepare_cse_uael_2019_protocol,
    )
    from src.bci.datasets.dataset2b.evaluation_labels import (
        load_dataset_2b_evaluation_labels,
        resolve_dataset_2b_evaluation_label_path,
    )

    raw_sessions = [
        load_bci_competition_iv_2b_session(
            data_2b, subject, index
        )
        for index in range(1, 6)
    ]

    sessions = [
        extract_dataset_2b_trials(raw)
        for raw in raw_sessions
    ]

    for session_index in (4, 5):
        raw = raw_sessions[session_index - 1]
        trials = sessions[session_index - 1]

        cue_count = sum(
            str(description).strip() == "783"
            for _, _, description in raw.annotations
        )

        if cue_count != len(trials.labels):
            raise ValueError(
                "Evaluation cue and extracted trial counts differ."
            )

        allowed_counts = (
            {120, 160} if subject == 2 else {160}
        )

        if cue_count not in allowed_counts:
            raise ValueError(
                f"Unexpected evaluation count: {cue_count}"
            )

        label_path = resolve_dataset_2b_evaluation_label_path(
            subject,
            session_index,
            data_directory=data_2b,
            labels_directory=labels_2b,
        )

        labels = load_dataset_2b_evaluation_labels(
            label_path,
            expected_trials=cue_count,
        )

        sessions[session_index - 1] = replace(
            trials,
            labels=labels,
        )

    protocol = prepare_cse_uael_2019_protocol(
        sessions,
        random_state=seed,
    )

    return PreparedTrialSignals(
        development=protocol.development,
        evaluation=protocol.evaluation,
    )