"""Standalone AutoSelector report built from a whitelist of fit summaries."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .html_report import _CSS, _REASONS, _text

_DECISIONS = {
    "confirmed": "Набор подтверждён",
    "provisional": "Предварительный набор",
    "empty": "Набор пуст",
}
_REASONS_AUTO = {
    **_REASONS,
    "policy_removed": "Вне набора, выбранного по ограничениям",
    "reversal_removed": "Замена из-за смены направления связи",
    "recent_alternative": "Выбран устойчивый на подборе признак",
    "no_alternative": "Подходящей замены нет",
    "failed_check": "Проверка замены не пройдена",
    "operating_insufficient": "Для проверки порога не хватило данных с обоими классами.",
    "operating_infeasible": "На подборе ни один набор не выполнил все условия. Предложение требует проверки.",
    "operating_drift": "На контроле фиксированный порог нарушил ограничения.",
    "family_removed": "Семейство не прошло сравнение",
    "prefer_simpler": "Выигрыш не оправдал дополнительное семейство или поля",
    "compact_incumbent": "Сохранён более узкий набор с лучшими AP и критерием",
    "stable_incumbent": "На малой выборке преимущество замены не подтвердилось",
    "dominated": "Замена проиграла на всех блоках и при исключении каждого блока",
    "fragile_expansion": "Более дорогой вариант не дал устойчивого прироста",
    "complexity": "Прирост не оправдал сложность",
    "memory": "Превышен бюджет памяти",
    "passed": "Подтверждён на подборе",
    "uncertain_gain": "Прирост меньше порога или неопределён",
    "review_removed": "Исключён при проверке вклада",
    "simplify": "Упрощение прошло проверку",
    "reference": "Сравнение с константой",
    "persistent_gain": "Ухудшение в целом и на последнем блоке",
    "recent_gain": "Выигрыш в свежем периоде",
    "protected": "Защищённый сигнал",
    "report_only": "Только диагностика",
    "keep": "Сохранён",
    "limited": "Недостаточно данных",
    "no_lift": "Нет выигрыша над константой",
    "weak_signal": "Сигнал не повторился",
    "multiple_signals": "Несколько информативных полей",
    "single_signal": "Подтверждается одно поле",
    "interaction": "Дополнительный сигнал в паре",
    "geometry_probe": "Проверка многомерной структуры",
    "history": "Доступна история или связи",
    "mixed_history": "Сочетания полей с историей",
    "limited_support": "Скрининг недоступен",
    "rare_support": "Мало наблюдений редкого класса",
    "saturated": "На подборе достигнут максимум",
    "disabled": "Генерация отключена",
    "forced": "Полный поиск задан явно",
    "no_time": "Нет времени события",
    "geometry_budget": "Недостаточно ресурсов для геометрии",
    "no_coordinates": "Нет координат для геометрии",
    "no_tuning": "Нет пригодного периода подбора",
    "weak_extras": "Слабый вклад дополнительных полей",
    "compact": "Компактный набор прошёл проверку",
    "keep_incumbent": "Сохранён исходный набор",
    "extra_signal": "Перемешивание ухудшает прогноз",
    "accepted": "Прирост выдержал проверку устойчивости на контрольном периоде.",
    "no_gain": "На контроле выбранный набор не улучшил базовый результат.",
    "unstable_gain": "Прирост положительный, но сопоставим с неопределённостью.",
    "insufficient_classes": "Состава классов недостаточно для сравнения.",
    "insufficient_blocks": "Недостаточно блоков для оценки устойчивости.",
    "no_candidates": "Нет набора для проверки.",
    "not_in_winner": "Вне лучшего набора",
    "empty": "У всех строк пропуск",
    "outside_top_k": "За пределами лимита отбора",
    "below_threshold": "Нет связи выше порога",
    "redundant": "Исключён после проверки",
    "representative": "Сохранён как представитель группы",
    "vif_resolved": "VIF снизился после другого исключения",
    "insufficient_support": "Слишком мало примеров класса",
    "quality_loss": "Без поля качество падает или недоступно",
    "unstable_score": "Ухудшился критерий по временным блокам",
    "block_loss": "AP снизилась в одном из временных блоков",
    "unseen_levels": "У представителя много новых категорий",
    "useful_contrast": "Разность с представителем улучшила AP",
    "ignored": "Исключён по схеме",
    "identifier": "Похож на идентификатор",
    "source_limit": "Лимит источников истории",
    "low_support": "Мало наблюдений",
    "duplicate": "Совпадение на всех строках поиска",
    "group_alternative": "Замена внутри группы",
    "monotone_alternative": "Совпадает порядок значений",
    "near_match": "Сходство требует проверки на модели",
    "conditional_signal": "Есть условная информация",
}
_FAMILIES = {
    "tabular_light": "Базовые табличные формулы",
    "tabular_medium": "Сочетания и отношения полей",
    "tabular_heavy": "Расширенные табличные формулы",
    "geometry_medium": "Соседи по классам",
    "geometry_heavy": "Расширенная геометрия классов",
    "input": "Исходное поле",
    "arrays": "Числовые массивы",
    "windows": "Окна журнала",
    "event_markov": "Переходы событий",
    "array_markov": "Переходы в массивах",
    "degrees": "Частоты связей",
    "intervals_and_patterns": "Интервалы и паттерны",
    "paths": "Временные пути",
    "hybrid": "Правила RIT и MCTS",
    "array_trends": "Тренды в массивах",
    "array_hmm": "Скрытые состояния в массивах",
    "beam_mdl": "Правила с отбором по MDL",
    "segments": "Сегменты истории",
    "gapped": "Паттерны с пропусками",
    "states": "Состояния журнала",
    "array_states": "Состояния массивов",
}
_ROLES = {
    "entity": "Сущность",
    "time": "Время",
    "label_available_at": "Доступность метки",
    "links": "Связи",
    "features": "Табличные поля",
    "events": "События",
    "values": "Числовая история",
    "sequences": "Массивы чисел",
    "symbols": "Массивы событий",
    "ignored": "Пропущены",
    "limited": "Сверх лимита источников истории",
}
_LIMIT = 250


def _value(x, key=""):
    if isinstance(x, (tuple, list)):
        visible = ", ".join(map(str, x[:_LIMIT]))
        suffix = f" и ещё {len(x) - _LIMIT}" if len(x) > _LIMIT else ""
        return visible + suffix or "—"
    if x is None or pd.isna(x):
        return "—"
    if isinstance(x, (bool, np.bool_)):
        return "Да" if x else "Нет"
    if isinstance(x, (float, np.floating)):
        if key in ("vif", "threshold") and np.isposinf(x):
            return "∞"
        return f"{x:.5g}" if np.isfinite(x) else "—"
    if key == "reason":
        if str(x).startswith("duplicate of "):
            return "Дубликат · " + str(x)[13:]
        return _REASONS_AUTO.get(x, x)
    return str(x)


def _grid(frame, fields, *, highlight=None):
    if frame.empty:
        return '<p class="sub">Нет записей.</p>'
    keys = [k for k in fields if k in frame]
    head = "".join(f'<th scope="col">{_text(fields[k])}</th>' for k in keys)
    items = []
    if len(frame) > _LIMIT:
        items.append(
            f'<p class="small">Первые {_LIMIT} из {len(frame)} строк. Полная таблица доступна в Python.</p>'
        )
    if len(frame) > 10:
        items.append(
            '<input type="search" aria-label="Фильтр таблицы" placeholder="Найти в таблице">'
        )
    items.append(f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>')
    wrap = {"feature", "features", "description", "detail", "formula", "ranks", "reason", "columns"}
    for row in frame.head(_LIMIT).to_dict("records"):
        css = ' class="ok"' if highlight and row.get(highlight) else ""
        items.append(f"<tr{css}>")
        for k in keys:
            cell = ' class="words"' if k in wrap else ""
            items.append(f"<td{cell}>{_text(_value(row[k], k))}</td>")
        items.append("</tr>")
    items.append("</tbody></table></div>")
    return "".join(items)


def _number(x, signed=False):
    if not np.isfinite(x):
        return "—"
    return f"{x:+.5g}" if signed else f"{x:.5g}"


def _selection(s):
    lookup = {}
    for family, table in s.generation_.items():
        if "feature" not in table:
            continue
        for row in table.itertuples():
            name = f"{family}__{row.feature}"
            if name in s.selected_features_:
                definition = getattr(row, "description", row.feature)
                if hasattr(row, "formula"):
                    definition = f"{row.formula} · {definition}"
                lookup[name] = definition
    output = []
    for feature in s.selected_features_:
        origin = s.report_.loc[s.report_.feature == feature, "source"].iloc[0]
        matches = s.screening_.loc[s.screening_.feature == feature].sort_values("rank")
        output.append(
            dict(
                feature=feature,
                source=_FAMILIES.get(origin, origin),
                formula=lookup.get(feature, "Без преобразования"),
                ranks=", ".join(f"{r.stage} / {r.method} · {r.rank}" for r in matches.itertuples())
                or "—",
            )
        )
    return _grid(
        pd.DataFrame(output),
        dict(
            feature="Поле на выходе",
            source="Источник",
            formula="Определение",
            ranks="Этап / метод · место",
        ),
    )


def _summary(s, a, metric):
    confirmed = bool(a.confirmed)
    note = _text(_value(a.reason, "reason"))
    if a.fallback:
        note += " Проверьте предложение на новых данных. confirmed_features_ пуст."
    if not a.tuning_valid:
        note += " Состав классов не позволил сопоставить наборы на подборе."
    palette = "" if confirmed else " warn"
    parts = [
        f'<div class="notice{palette}"><b>{_text(_DECISIONS[a.decision])}</b><p>{note}</p></div>',
        "<article><h2>Выбранные поля · transform</h2>",
    ]
    winners = s.trials_.loc[s.trials_.winner.astype(bool)]
    if getattr(s, "positive_label_", None) is not None:
        parts.append(f'<p class="sub">Положительный класс · {_text(str(s.positive_label_))}</p>')
    if not winners.empty:
        row = winners.iloc[0]
        label = "Первичный турнир" if a.tuning_valid else "Предложение"
        parts.append(f'<p class="sub">{label} · {_text(row.stage)} / {_text(row.method)}</p>')
    parts.append(_selection(s))
    if hasattr(s, "operating_trials_"):
        policy = s.policy
        goal = {
            "recall": "Максимум полноты",
            "monetary_recall": "Максимум защищённой суммы",
            "cost": "Минимум расходов",
        }[policy.objective]
        counts = s.operating_trials_.attrs
        parts.append(f"""</article><article><h2>Рабочий порог · {goal}</h2>
        <p>FPR ≤ {policy.max_fpr:.4%} · recall ≥ {policy.min_recall:.4%}</p>
        <p>Калибровка {counts["calibration_rows"]} · Сравнение {counts["validation_rows"]}
        · Исключено из калибровки {counts["purged"]}</p>""")
        limits = []
        if policy.max_alerts is not None:
            limits.append(f"Срабатываний ≤ {policy.max_alerts} на выборку")
        if policy.max_alert_rate is not None:
            limits.append(f"Доля срабатываний ≤ {policy.max_alert_rate:.3%}")
        if policy.min_monetary_recall:
            limits.append(f"Доля суммы ≥ {policy.min_monetary_recall:.3%}")
        if policy.max_feature_cost is not None:
            limits.append(f"Цена признаков ≤ {policy.max_feature_cost:g} на строку")
        if policy.validation_periods > 1:
            limits.append(
                f"Условия должны выполняться в {policy.min_pass_fraction:.1%} из {policy.validation_periods} периодов"
            )
        if limits:
            parts.append("<p>" + " · ".join(limits) + "</p>")
        rates = dict(
            threshold="Порог",
            alerts="Срабатывания",
            alert_rate="Доля срабатываний",
            fpr="FPR",
            recall="Recall",
            monetary_recall="Доля суммы",
            feature_cost="Цена признаков",
            mean_cost="Расход на строку",
            pass_fraction="Доля успешных периодов",
            feasible="Условия выполнены",
        )
        parts.append(
            _grid(
                s.operating_trials_,
                dict(
                    features="Набор",
                    calibration_fpr="FPR калибровки",
                    calibration_recall="Recall калибровки",
                    **rates,
                    validation_ap="AP на сравнении",
                    protected="Замена отклонена по AP",
                    winner="Выбран",
                ),
                highlight="winner",
            )
        )
        parts.append("<h3>Контроль с фиксированным порогом</h3>")
        parts.append(
            _grid(s.operating_audit_, dict(**rates, savings="Экономия к отсутствию сработок"))
        )
        if policy.validation_periods > 1 and hasattr(s, "operating_periods_"):
            periods = s.operating_periods_.copy()
            if not periods.empty:
                periods["phase"] = periods.phase.map({"validation": "Подбор", "audit": "Контроль"})
                parts.append("<h3>Устойчивость порога по периодам</h3>")
                parts.append(
                    _grid(
                        periods,
                        dict(
                            phase="Этап", period="Период", rows="Строк", **rates, passed="Выполнено"
                        ),
                    )
                )
        if hasattr(s, "pricing_") and not s.pricing_.empty:
            table = s.pricing_.copy()
            table["status"] = table.status.map(
                {"ok": "В бюджете", "over_budget": "Слишком дорого", "unpriced": "Цена неизвестна"}
            )
            parts.append(
                "<h3>Стоимость расчёта признаков</h3><p>Общие источники оплачиваются один раз на строку. Цены задаются при запуске.</p>"
            )
            parts.append(
                _grid(
                    table,
                    dict(
                        features="Набор",
                        inputs="Исходные поля",
                        computed="Производные",
                        unpriced="Нет цены",
                        feature_cost="Цена на строку",
                        status="Статус",
                    ),
                )
            )
        parts.append("""<p class="small">Доли даны от 0 до 1. Ограничения проверяются на наблюдаемых данных.
        Порог относится к модели отбора. После переобучения оцените новый порог отдельно.</p>""")
    parts.append(f"</article><article><h2>Контроль · {metric}</h2>")
    if np.isfinite(a.score):
        scale = min(1.0, max(0.001, float(a.baseline), float(a.score)) * 1.1)
        description = (
            "Среднее AP по всем классам"
            if a.metric == "macro_ap"
            else "Average Precision для последнего класса после сортировки"
        )
        parts.append(f'<p class="sub">{description} · Шкала от 0 до {_number(scale)}</p>')
        for label, val in (("Константа", a.baseline), ("Набор", a.score)):
            parts.append(f"""<div class="compare"><span>{label}</span>
                <meter aria-label="{label}" min="0" max="{scale:.10g}"
                value="{float(val):.10g}"></meter><b>{_number(val)}</b></div>""")
        parts.append(f"""<p>Прирост <b>{_number(a.gain, True)}</b> · Блочная ошибка
          <b>{_number(a.block_se)}</b> · Запас <b>{_number(a.margin, True)}</b></p>""")
    parts.append("""<p class="small">Контроль проверяет один заранее выбранный набор
    против константы по частотам классов. Для подтверждения прирост должен превышать
    1,64 блочной стандартной ошибки. Ошибка оценивается исключением последовательных блоков.
    Для оценки качества на новых данных нужна отдельная проверка.</p></article>""")
    meta = s.sample_
    parts.append(f"""<article><h2>Разбиение по порядку строк</h2>
    <p>На входе {int(meta["input_rows"])} · В рабочем окне {int(meta["window_rows"])} ·
    Исключено {int(meta["purged"])}</p><div class="flow">""")
    for key, title in (("discovery", "Поиск"), ("tuning", "Подбор"), ("audit", "Контроль")):
        parts.append(f"<div><b>{int(meta[key])}</b> {title}</div>")
    parts.append("</div></article>")
    if "strategy" in meta:
        parts.append(f"""<article><h2>Охват и ресурсы</h2>
        <p>Стратегия {_text(meta["strategy"])} · В отборе {meta["used_rows"]:,} ({meta["coverage"]:.3%}) ·
        Для истории {meta["history_only"]:,} · Взвешенная AP {_value(meta["weighted_ap"])}</p>
        <p>Число примеров по классам в трёх периодах {_text(str(meta["class_counts"]))}</p>
        <p>Устройство {_text(s.resources_["device"])} · Потоки {s.resources_["threads"]} ·
        Рабочий бюджет {meta["memory_budget_bytes"] / 2**20:.0f} МиБ</p>""")
        if not s.horizons_.empty:
            parts.append("<h3>Горизонты поиска</h3>")
            parts.append(
                _grid(
                    s.horizons_,
                    dict(horizon="Период", rows="Строк", leader="Лидер", score="Оценка"),
                )
            )
            parts.append(
                _grid(
                    s.drift_,
                    dict(
                        feature="Поле",
                        historical_mi="Ранее",
                        recent_mi="Недавно",
                        full_mi="За весь поиск",
                        rank_gain="Подъём в ранге",
                    ),
                )
            )
        parts.append("</article>")
    return "".join(parts)


def _comparison(s, metric):
    parts = []
    if hasattr(s, "generation_plan_"):
        plan = s.generation_plan_.copy()
        plan["family"] = plan.family.map(lambda k: _FAMILIES.get(k, k))
        plan["action"] = plan.action.map({"run": "Запуск", "skip": "Пропуск"})
        parts.append("<article><h2>План генерации</h2>")
        parts.append(
            _grid(plan, dict(stage="Этап", family="Семейство", action="Действие", reason="Причина"))
        )
        if not s.signal_report_.empty:
            parts.append(
                "<h3>Сигнал на ранних данных</h3><p>Выигрыш в сумме логарифмов вероятностей помогает выбрать направления поиска. Статистическую значимость нужно проверять отдельно.</p>"
            )
            parts.append(
                _grid(
                    s.signal_report_,
                    dict(
                        feature="Поле",
                        log_gain="Выигрыш",
                        partner="Партнёр",
                        joint_gain="Вместе",
                        extra_gain="Сверх одного",
                        supported="Есть сигнал",
                        trend="Устойчивый тренд",
                    ),
                )
            )
        if hasattr(s, "pair_report_") and not s.pair_report_.empty:
            parts.append(
                "<h3>Проверка взаимодействий</h3><p>Два условия, построенные на ранних строках, проверяются вместе и по отдельности на более поздних. Выигрыш измеряется в натах. "
                "Режим guided также может проверять хвосты распределений и отдельные категории при редком событии.</p>"
            )
            pairs = s.pair_report_.copy()
            if "split" in pairs:
                pairs["split"] = pairs["split"].map({"central": "Базовые", "tail": "Редкие"})
            parts.append(
                _grid(
                    pairs,
                    dict(
                        left="Первый",
                        right="Второй",
                        split="Условия",
                        joint_gain="Вместе",
                        extra_gain="Сверх одного",
                        supported="Приоритет",
                    ),
                )
            )
        if hasattr(s, "nonlinear_report_") and not s.nonlinear_report_.empty:
            parts.append(
                "<h3>Нелинейные зависимости</h3><p>Коэффициент Чаттерджи на двух частях истории. Устойчивые сигналы попадают в дополнительную проверку моделью.</p>"
            )
            parts.append(
                _grid(
                    s.nonlinear_report_,
                    dict(
                        feature="Поле",
                        early_xi="ξ в начале",
                        late_xi="ξ позднее",
                        proposed="Предложено",
                    ),
                )
            )
        if hasattr(s, "previews_") and not s.previews_.empty:
            parts.append(
                "<h3>Предварительный отбор в тяжёлом режиме</h3><p>Итоговые оценки получают только наборы, прошедшие полное обучение.</p>"
            )
            parts.append(
                _grid(
                    s.previews_,
                    dict(
                        features="Набор",
                        train_rows="Строк обучения",
                        preview_score="Предварительная оценка",
                        promoted="Проверен полностью",
                    ),
                )
            )
        if not s.selection_checks_.empty:
            parts.append("<h3>Проверка компактного набора</h3>")
            parts.append(
                _grid(
                    s.selection_checks_,
                    dict(
                        stage="Этап",
                        previous="Было",
                        candidate="Кандидат",
                        delta="Изменение",
                        block_se="Станд. ошибка",
                        last_delta="Последний блок",
                        permutation_wins="Побед до перемешивания",
                        permutations="Перемешиваний",
                        accepted="Принят",
                        reason="Решение",
                    ),
                )
            )
        parts.append("<h3>Итоговый набор по блокам подбора</h3>")
        parts.append(
            _grid(
                s.validation_blocks_,
                dict(
                    block="Блок", rows="Строк", baseline="Константа", score=metric, gain="Прирост"
                ),
            )
        )
        parts.append(
            f"<p>Входные поля для transform с DataFrame · {_text(_value(tuple(s.required_features_)))}</p></article>"
        )
    if hasattr(s, "_input_profile_") and s.required_features_:
        parts.append(
            "<article><h2>Проверка входных данных</h2>"
            "<p>Профили построены на поисковой части. Перед расчётом на новых данных вызовите "
            "<code>selector.validate_input(X)</code>. Проверка по выборке может пропустить редкие изменения.</p>"
        )
        parts.append(
            _grid(
                s.input_schema_,
                dict(
                    name="Поле",
                    kind="Тип",
                    profile="Профиль",
                    dim="Размерность",
                    n_reference="Строк в профиле",
                    reference_missing="Доля пропусков",
                ),
            )
        )
        parts.append("</article>")
    if hasattr(s, "funnel_"):
        funnel = s.funnel_.copy()
        funnel["stage"] = funnel.stage.map(
            {
                "input": "Исходные поля",
                "generation": "Генераторы",
                "post_generation": "Очистка после генерации",
                "tournament": "Сравнение наборов",
                "review": "Повторная проверка вклада",
                "family_tournament": "Сравнение семейств",
                "operating_policy": "Ограничения FPR и recall",
                "reversal": "Защита при смене направления",
                "redundancy": "Финальная проверка",
            }
        )
        parts.append("<article><h2>Путь признаков до модели</h2>")
        parts.append(
            _grid(
                funnel,
                dict(
                    stage="Этап", candidates="Проверено", retained="Оставлено", excluded="Отсеяно"
                ),
            )
        )
        parts.append(
            """<p class="small">Генераторы возвращают короткие списки. При совместной очистке копии удаляются, близкие варианты рассматриваются отдельно. Турнир включает исходные поля и доступные замены.</p>"""
            f'<p class="small">Отброшенные копии, пустые поля, константы и копии цели заняли бы {funnel.attrs["avoided_cells"]:,} ячеек при расчёте на всей входной таблице.</p></article>'
        )
    if hasattr(s, "reversal_") and s.reversal_.reason.item() in {
        "recent_alternative",
        "no_alternative",
        "failed_check",
        "report_only",
    }:
        parts.append("<article><h2>Смена направления связи</h2>")
        parts.append(
            "<p>К концу подбора исходный набор стал ранжировать объекты в обратном порядке. "
            "Проверка ищет один исходный признак с повторяемым выигрышем на истории. "
            "AP обоих вариантов показана на последнем блоке подбора. "
            "Итоговый контроль проходит отдельно.</p>"
        )
        parts.append(
            _grid(
                s.reversal_,
                dict(
                    features="Исходный набор",
                    first_auc="AUC в начале",
                    last_auc="AUC в конце",
                    last_ap="AP набора",
                    prior="Доля событий",
                    supported="Поддержаны историей",
                    candidate="Замена",
                    candidate_ap="AP замены",
                    accepted="Принята",
                    reason="Вывод",
                ),
                highlight="accepted",
            )
        )
        parts.append("</article>")
    if hasattr(s, "family_tournament_") and not s.family_tournament_.empty:
        results = s.family_tournament_.copy()
        labels = {
            "history": "История",
            "formulas": "Формулы",
            "rules": "Правила",
            "geometry": "Соседи",
            "graph": "Граф",
            "temporal": "Интервалы",
            "embeddings": "Эмбеддинги",
        }
        results["families"] = results.families.map(
            lambda keys: ", ".join(labels.get(k, k) for k in keys) or "Исходные поля"
        )
        results["block_ap"] = results.block_ap.map(lambda x: " / ".join(_number(v) for v in x))
        results.loc[results.reason == "reference", "reason"] = "База сравнения"
        parts.append("<article><h2>Турнир семейств генераторов</h2>")
        parts.append(
            "<p>Все наборы проверены на одних блоках подбора. Первая строка служит базой. "
            "Победитель учитывает выигрыш, устойчивость и сложность. "
            "Перед окончательным контролем проводится проверка избыточности.</p>"
        )
        if results.attrs.get("mode") == "report":
            parts.append("<p>Режим отчёта. Выбор семьи не меняет состав набора.</p>")
        if results.attrs.get("sparse"):
            support = _number(results.attrs["min_class_support"])
            parts.append(
                f"<p>Минимальный эффективный размер класса в блоке — {support}. "
                "При замене прошедшего проверку набора учитывается устойчивость AP "
                "к исключению отдельных периодов.</p>"
            )
            if results.attrs.get("guard"):
                low = _number(results.attrs["switch_min"])
                high = _number(results.attrs["switch_max"])
                parts.append(
                    "<p>Замена отклонена. При исключении блоков изменение AP относительно "
                    f"прежнего финалиста составляло от {low} до {high}.</p>"
                )
        parts.append(
            _grid(
                results,
                dict(
                    families="Семейства",
                    size="Полей",
                    tune_ap=metric,
                    block_ap="AP по блокам",
                    delta="Δ AP",
                    worst_delete_gain="Мин. Δ AP к базе без одного блока",
                    block_se="Ошибка Δ",
                    threshold="Порог",
                    score="Критерий",
                    permutation_wins="Побед при проверке",
                    permutations="Перестановок",
                    builder_width="Выходов builders",
                    matrix_bytes="Матрица, байт",
                    reason="Причина",
                    winner="Победитель",
                    selected="Передан дальше",
                    features="Поля",
                ),
                highlight="selected",
            )
        )
        parts.append(
            '<p class="small">Матрица оценена для float64 на строках поиска и подбора. '
            "Это ориентир для сравнения, пиковое потребление памяти может отличаться. "
            "Порог Δ служит эвристикой отбора. Прочерк означает, что проверка не проводилась или данных недостаточно.</p></article>"
        )
    parts.append("<article><h2>Новые предложения по этапам</h2>")
    leaders = []
    for stage, group in s.trials_.groupby("stage", sort=False):
        best = group.sort_values(["score", "size"], ascending=[False, True], kind="stable").iloc[0]
        if not group["score"].notna().any():
            best = group.sort_values("winner", ascending=False, kind="stable").iloc[0]
        leaders.append(dict(stage=stage, trials=len(group), **best.drop("stage").to_dict()))
    fields = dict(
        stage="Этап",
        method="Метод",
        size="Полей",
        tune_ap=metric,
        score="Критерий",
        advance_gain="Δ к лидеру",
        advance_se="Ошибка Δ",
        advance_threshold="Порог Δ",
        advanced="Сменил лидера",
        winner="Победитель турнира",
    )
    parts.append(_grid(pd.DataFrame(leaders), dict(trials="Наборов", **fields), highlight="winner"))
    parts.append("""<p class="small">Для каждого этапа с новыми наборами показано одно предложение
        с наибольшим критерием. Балл учитывает качество по блокам и размер набора.
        Для смены лидера нужен прирост выше порога. На среднем и тяжёлом этапах порог растёт с числом новых наборов. Можно также сократить набор без потери AP.
        Прочерк означает, что оценка недоступна.</p></article>""")
    ranked = s.trials_.sort_values(["winner", "score"], ascending=False, kind="stable")
    parts.append("<article><h2>Сравнение наборов</h2>")
    parts.append(_grid(ranked, dict(**fields, features="Состав"), highlight="winner"))
    parts.append("</article>")
    if hasattr(s, "redundancy_"):
        checks = s.redundancy_
        parts.append(f"""<article><h2>Проверка избыточности</h2>
            <p>После турнира осталось {len(checks)} полей. На контроль передано
            {len(s.selected_features_)}. В таблице показан результат проверки на периоде подбора.</p>""")
        parts.append(
            _grid(
                checks,
                dict(
                    feature="Поле",
                    selected="Оставлено",
                    reason="Решение",
                    representative="С чем сравнили",
                    methods="Методы",
                    strength="Сила связи",
                    unique_mi="Уникальная MI",
                    monotonic="Монотонная формула",
                    vif="Исходный VIF",
                    step="Порядок",
                    before="AP до",
                    without="AP без поля",
                    loss="Потеря AP",
                    contrast="AP с остатком",
                    unseen_share="Доля новых категорий",
                    worst_block_loss="Худшая потеря по блокам",
                ),
                highlight="selected",
            )
        )
        parts.append("""<p class="small">Положительная потеря означает, что после исключения
            качество снизилось. Для близких чисел дополнительно проверяется остаток
            линейной регрессии одного поля на другое. Для нескольких классов показана макро AP.
            Прочерк означает, что оценка не проводилась или недоступна.</p></article>""")
    parts.append("<article><h2>Ход расчёта</h2>")
    parts.append(
        _grid(
            s.steps_,
            dict(
                stage="Этап",
                method="Метод",
                candidates="Рассмотрено",
                retained="Оставлено",
                seconds="Секунды",
                detail="Детали",
            ),
        )
    )
    parts.append("""<p class="small">Для генератора приведено число предложений,
        для турнира — число новых наборов и размер текущего лидера.</p></article>""")
    return "".join(parts)


def _diagnostics(s):
    if not hasattr(s, "passport_"):
        return ""
    b = s.review_budget_
    parts = [
        "<article><h2>Паспорта финалистов</h2>",
        "<p>Квантили, пропуски и информация рассчитаны на выборке поиска. Время указано для всего семейства. Пустая ячейка означает, что показатель не рассчитан.</p>",
    ]
    parts.append(
        _grid(
            s.passport_,
            dict(
                feature="Поле",
                selected="В итоге",
                family="Семейство",
                sources="Входы",
                formula="Расчёт",
                dtype="Тип",
                profile_rows="Строк",
                missing_rate="Доля пропусков",
                unique="Уникальных",
                q10="10%",
                median="Медиана",
                q90="90%",
                mi="MI, нат",
                nearest="Ближайшее",
                association="Метод",
                strength="Связь",
                conditional_mi="Условная MI, нат",
                loco="Вклад поля",
                family_loco="Вклад семейства",
                family_seconds="Секунды",
            ),
            highlight="selected",
        )
    )
    parts.append("</article>")
    if b["mode"] == "off":
        return "".join(parts)
    parts.append("<article><h2>Устойчивость и шум</h2>")
    parts.append(
        f"<p>Перестановок на блок · {int(b['permutations'])}. Сравнений наборов · {int(b['comparisons'])} из {int(b['comparison_limit'])}. Повторных обращений к кэшу · {int(b['reused'])}.</p>"
    )
    if b["reason"] != "measured":
        parts.append(f"<p>Ограничение диагностики · {_text(b['reason'])}</p>")
    status = s.stability_.copy()
    status["status"] = status.status.map(
        dict(
            stable="Устойчивая",
            emerging="Новая",
            fading="Затухающая",
            reversed="Смена направления",
            intermittent="Нерегулярная",
            unresolved="Слабая",
            limited="Мало данных",
        )
    )
    parts.append(
        _grid(
            status,
            dict(
                feature="Поле",
                frequency="Частота отбора",
                earlier="Поиск",
                recent="Подбор",
                blocks="Блоков",
                status="Связь",
                late_peak="Поздний рост",
                distribution_tv="Сдвиг TV",
                early_missing="Пропуски ранее",
                recent_missing="Пропуски сейчас",
            ),
        )
    )
    parts.append(
        "<details><summary>Отбор по периодам</summary>"
        + _grid(
            s.stability_blocks_,
            dict(
                feature="Поле",
                period="Период",
                block="Блок",
                rows="Строк",
                mi="MI, нат",
                shadow_limit="Порог",
                hit="Выбран",
                direction="Направление",
            ),
        )
        + "</details>"
    )
    parts.append(
        "<h3>Теневые признаки</h3><p>Оценки на пороге статистики каждой строки относятся к проверенному списку. Они не гарантируют долю ошибок финального набора.</p>"
    )
    parts.append(
        _grid(
            s.shadow_report_,
            dict(
                feature="Поле",
                statistic="Статистика",
                shadow_tail="Доля превышений",
                expected_false="Ожидаемо шумовых",
                discoveries="Выше порога",
                estimated_fdp="Оценка доли шума",
            ),
        )
    )
    parts.append(
        "<h3>Вклад семейств и отдельных полей</h3><p>Вклад равен AP исходного набора минус AP кандидата. Положительное значение говорит в пользу исходного набора.</p>"
    )
    parts.append(
        _grid(
            s.family_loco_,
            dict(
                kind="Сравнение",
                family="Семейство",
                removed="Исключены",
                added="Добавлены",
                baseline_ap="AP до",
                candidate_ap="AP после",
                contribution="Вклад",
                block_se="Станд. ошибка",
                last_contribution="Последний блок",
                log_contribution="Вклад в лог. оценку",
                log_se="Ошибка лог. оценки",
                accepted="Принято",
                reason="Решение",
            ),
            highlight="accepted",
        )
    )
    return "".join(parts) + "</article>"


def _screening(s):
    report = _grid(
        s.report_,
        dict(
            feature="Поле",
            rank="Позиция",
            source="Источник",
            score="Среднее 1 / ранг",
            selected="В наборе",
            reason="Решение",
        ),
        highlight="selected",
    )
    separate = _grid(
        s.screening_,
        dict(
            feature="Поле",
            stage="Этап",
            method="Метод",
            rank="Место",
            score="Балл",
            reason="Решение метода",
        ),
    )
    return f"""<article><h2>Кандидаты и причины отбора</h2>
    <p class="sub">Сначала идут поля итогового набора. Среднее обратных мест показывает,
    как высоко поле поднималось в проверках. Окончательный выбор учитывает качество всего набора.</p>
    {report}</article><article><h2>Оценки по методам</h2>
    <p class="sub">Сравнивайте баллы внутри одного метода и этапа.</p>{separate}</article>"""


def _generation(s):
    parts = ["<article><h2>Роли столбцов</h2>"]
    roles = [
        dict(role=label, columns=s.schema_[key])
        for key, label in _ROLES.items()
        if s.schema_.get(key)
    ]
    parts.append(_grid(pd.DataFrame(roles), {"role": "Роль", "columns": "Имена"}))
    if hasattr(s, "cleaning_"):
        parts.append("</article><article><h2>Очистка исходных полей на первом периоде</h2>")
        parts.append(
            _grid(
                s.cleaning_,
                dict(
                    feature="Поле",
                    selected="Прошло очистку",
                    reason="Причина",
                    duplicate_of="Копия поля",
                ),
                highlight="selected",
            )
        )
    if hasattr(s, "generated_cleaning_") and len(s.generated_cleaning_):
        if not s.input_groups_.empty:
            parts.append("<details><summary>Выбор входов формул</summary>")
            parts.append(
                _grid(
                    s.input_groups_,
                    dict(
                        stage="Этап",
                        feature="Поле",
                        representative="Представитель",
                        method="Мера",
                        strength="Сила",
                        deferred="Отложено",
                    ),
                )
            )
            parts.append("</details>")
        parts.append("</article><article><h2>Очистка после генерации</h2>")
        parts.append(
            _grid(
                s.generated_cleaning_,
                dict(
                    stage="Этап",
                    family="Генератор",
                    feature="Поле",
                    selected="В основной список",
                    reason="Решение",
                    representative="С чем сравнили",
                    method="Мера",
                    strength="Сила",
                    conditional_mi="Условная MI, нат",
                ),
                highlight="selected",
            )
        )
    if getattr(s, "geometry_", None):
        notes = {
            "no_time": "нет времени события",
            "no_coordinates": "нет числовых полей",
            "geometry_budget": "ограничение по памяти или числу классов",
            "evaluated": "проверены соседи из предыдущих блоков",
        }
        for stage, reason in s.geometry_.items():
            parts.append(
                f"<p>Геометрия · {_text(stage)} · {_text(notes.get(reason, _REASONS_AUTO.get(reason, reason)))}</p>"
            )
    parts.append("</article><article><h2>Проверенные генераторы</h2>")
    if not s.generation_:
        parts.append("<p>Генераторы на этом запуске не применялись.</p>")
    else:
        parts.append("""<p class="sub">«Отобран» означает прохождение самого генератора.
            Повторы могут быть исключены до сравнения наборов. Раскройте строку, чтобы увидеть формулы.</p>""")
    for family, table in s.generation_.items():
        used = int((s.report_.selected & (s.report_.source == family)).sum())
        kept = int(table.selected.sum()) if "selected" in table else 0
        parts.append(f"""<details><summary>{_text(_FAMILIES.get(family, family))} · {_text(family)}
            <span>Строк {len(table)} · Отобрано {kept} · В итоге {used}</span></summary>""")
        if kept:
            table = table.sort_values("selected", ascending=False, kind="stable")
        parts.append(
            _grid(
                table,
                dict(
                    feature="Поле",
                    description="Определение",
                    formula="Формула",
                    sources="Исходные поля",
                    class_label="Класс",
                    k="Соседей",
                    coverage="Покрытие",
                    rank="Место",
                    method="Метод",
                    metric="Шкала",
                    score="Балл",
                    support="Поддержка",
                    selected="Отобран",
                    reason="Причина",
                ),
                highlight="selected",
            )
        )
        parts.append("</details>")
    parts.append("</article>")
    return "".join(parts)


_STYLES = """
.compare{display:grid;grid-template-columns:92px 1fr 80px;gap:12px;align-items:center;margin:8px 0}
.compare b{text-align:right}meter{width:100%;height:20px;accent-color:var(--teal)}
meter::-webkit-meter-bar{background:#edf2f6;border:none}
meter::-webkit-meter-optimum-value{background:var(--teal)}
.compare:first-of-type meter::-webkit-meter-optimum-value{background:#8faeca}
.flow{display:flex;gap:8px;flex-wrap:wrap}.flow div{flex:1;background:#edf4fa;padding:12px 16px;
border-radius:8px;min-width:130px}.flow b{display:block;font-size:20px;color:var(--blue)}
th{position:sticky;top:0}td.words{text-align:left;white-space:normal;min-width:155px;
max-width:420px;overflow-wrap:anywhere}td{vertical-align:top}
.scroll{max-height:62vh}details+details{border-top:1px solid var(--rule)}
summary{padding:12px 0;cursor:pointer;font-weight:600;overflow-wrap:anywhere}
summary span{display:block;font-size:13px;font-weight:400;color:var(--muted);padding-left:18px}
input[type=search]{padding:8px 12px;font:inherit;color:inherit;width:min(100%,340px);
border-radius:7px;border:1px solid #afc4d2;margin-bottom:12px}
@media print{[data-page][hidden]{display:block!important}.scroll{max-height:none}input{display:none}}
"""
_ACTIONS = """
const all=sel=>Array.from(document.querySelectorAll(sel));
all('[data-tab]').forEach(button=>button.addEventListener('click',()=>{
  all('[data-tab]').forEach(b=>b.setAttribute('aria-pressed',String(b===button)));
  all('[data-page]').forEach(p=>p.hidden=p.dataset.page!==button.dataset.tab);
  window.scrollTo(0,0);
}));
all('input[type=search]').forEach(field=>field.addEventListener('input',()=>{
  const text=field.value.toLowerCase().trim();
  field.nextElementSibling.querySelectorAll('tbody tr').forEach(row=>{
    row.hidden=!row.textContent.toLowerCase().includes(text);
  });
}));
"""


def render(selector, path=None, contributions=None, costs=None):
    """Return offline HTML or write UTF-8 to path. Do not serialize estimator state."""
    s = selector
    a = s.audit_.iloc[0]
    metric = "Макро AP" if a.metric == "macro_ap" else "AP"
    pages = [
        ("result", "Итог", _summary(s, a, metric)),
        ("stages", "Сравнение этапов", _comparison(s, metric)),
        ("features", "Признаки", _diagnostics(s) + _screening(s)),
        ("generators", "Генераторы", _generation(s)),
    ]
    nav, blocks = [], []
    if getattr(s, "passport_", pd.DataFrame()).shape[0]:
        from .card_html import cards

        pages.insert(2, ("cards", "Карточки", cards(s, contributions, costs)))
    for i, (name, title, body) in enumerate(pages):
        active = "true" if not i else "false"
        nav.append(f'<button data-tab="{name}" aria-pressed="{active}">{title}</button>')
        hidden = " hidden" if i else ""
        blocks.append(f'<section data-page="{name}"{hidden}>{body}</section>')
    content = f"""<!doctype html><html lang="ru"><head><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>MIFSift · Автоматический отбор</title><style>{_CSS}{_STYLES}</style></head>
    <body><header><div><div class="brand"><i></i>MIFSIFT AUTO · {_text(s.effort)}</div>
    <h1>Автоматический отбор признаков</h1>
    <div class="summary">
    <div><b>{len(s.selected_features_)}</b><span>Выходных полей</span></div>
    <div><b>{len(s.trials_)}</b><span>Наборов на подборе</span></div>
    <div><b>{_number(a.score)}</b><span>{metric} на контроле</span></div>
    <div><b>{_number(a.gain, True)}</b><span>Прирост к константе</span></div></div></div></header>
    <nav><div>{"".join(nav)}</div></nav><main>{"".join(blocks)}</main>
    <footer>Сохранены агрегаты, имена полей и определения. Формулы могут содержать значения категорий.</footer>
    <script>{_ACTIONS}
    const picker=document.getElementById('card-choice');
    function showCard(i) {{
      picker.value=String(i);
      all('[data-card]').forEach(x=>x.hidden=x.dataset.card!==picker.value);
    }}
    if(picker) {{
      picker.addEventListener('change',()=>showCard(picker.value));
      all('[data-jump]').forEach(b=>b.onclick=()=>{{showCard(b.dataset.jump);picker.focus();picker.scrollIntoView({{block:"center"}});}});
    }}
    </script></body></html>"""
    if path is None:
        return content
    output = Path(path)
    output.write_text(content, encoding="utf-8")
    return output
