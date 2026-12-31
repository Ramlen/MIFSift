// Exercise only the site's own generated release page. No browser or extra packages in CI.
"use strict";
const fs = require("node:fs");
const vm = require("node:vm");
const assert = require("node:assert/strict");
const html = fs.readFileSync(process.argv[2], "utf8");
const inside = (start, end) => html.split(start)[1].split(end)[0];

class Element {
    constructor(name) {
        this.name = name;
        this.value = "";
        this.children = [];
        this.handlers = {};
    }

    append(el) { this.children.push(el); }
    replaceChildren() { this.children = []; }
    add(el) {
        this.append(el);
        if (el.selected) this.value = el.value;
    }
    setAttribute(name, val) { this[name] = val; }
    addEventListener(name, callback) { this.handlers[name] = callback; }
    querySelectorAll(selector) {
        return this.children.flatMap(el => el.name === selector ? [el] : el.querySelectorAll(selector));
    }
}

const nav = [...html.matchAll(/<button[^>]*data-page="([a-z]+)"/g)].map(match =>
    Object.assign(new Element("button"), { dataset: { page: match[1] } })
);
const ids = {
    results: new Element("main"),
    filters: new Element("form"),
    data: { textContent: inside('type="application/json">', "</script>") }
};
const context = {
    location: { hash: "#guard/beyond_ceiling" },
    window: { addEventListener: (key, handler) => context[key] = handler },
    history: { replaceState: (state, title, hash) => context.location.hash = hash },
    document: {
        getElementById: name => ids[name],
        querySelectorAll: selector => selector === "nav button" ? nav : [],
        createElement: name => new Element(name)
    },
    Option: class {
        constructor(label, value, _, selected) {
            Object.assign(this, { label, value, selected });
        }
    }
};
vm.runInNewContext(inside("<script>", "</script>"), context, { timeout: 5000 });
assert(ids.results.innerHTML.includes("Условие нарушено"));
for (const hash of ["#__proto__/hello", "#path/__proto__", "#auto/<script>/alert", "#constructor"]) {
    context.location.hash = hash;
    context.hashchange();
    assert(!ids.results.innerHTML.includes("<script>"));
}

// Each URL restore recreates the selects. Fetch fresh elements before every change.
const fields = () => ids.filters.querySelectorAll("select");
context.location.hash = "#auto/musk/light";
context.hashchange();
assert.equal(fields()[1].value, "medium");
assert(fields()[1].children[0].disabled);
assert(ids.results.innerHTML.includes("21 молекула"));
assert(ids.results.innerHTML.includes("#path/musk"));
context.location.hash = "#auto/musk/heavy";
context.hashchange();
assert(ids.results.innerHTML.includes("Предварительный набор"));
assert(ids.results.innerHTML.includes("Контроль отклонил сокращение"));
fields()[0].value = "creditcard";
fields()[0].handlers.change();
assert(!fields()[1].children[0].disabled);
const routes = new Set();
function exercise(page, index = 0) {
    if (index < fields().length) {
        let count = 0;
        for (const option of fields()[index].children) {
            if (option.disabled) continue;
            const field = fields()[index];
            field.value = option.value;
            field.handlers.change();
            count += exercise(page, index + 1);
        }
        return count;
    }
    const output = ids.results.innerHTML;
    assert(output.length > 200);
    assert.doesNotMatch(output, /undefined|null|\bNaN\b|Infinity|<script/);
    const expected = "#" + [page, ...fields().map(el => el.value)].join("/");
    assert.equal(context.location.hash, expected);
    routes.add(expected.slice(1));
    context.hashchange();
    assert.equal(ids.results.innerHTML, output);
    return 1;
}

const counts = {};
for (const button of nav) {
    button.handlers.click();
    assert.equal(nav.filter(el => el["aria-pressed"] === "true").length, 1);
    counts[button.dataset.page] = exercise(button.dataset.page);
}
assert.deepEqual(counts, {
    auto: 51, path: 4, serving: 3, drift: 16, guard: 5, admission: 3, shadow: 12, perf: 5
});
assert.equal(routes.size, 99);
if (process.argv.includes("--routes")) {
    console.log(JSON.stringify([...routes]));
} else {
    console.log("Checked all comparison views and shared URLs", counts);
}
