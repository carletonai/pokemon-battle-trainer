// Writes gen1_data.json from the Showdown clone: every Gen 1 species and move in number order, each
// species' types and base stats, each move's PP, type, power and accuracy, the type chart, and
// every set a random-battle Pokémon can get, with its chance and final stats.
// Run it again after updating Showdown: node gen1_data.js
'use strict';
const fs = require('fs');
const SD = __dirname + '/pokemon-showdown';
const dex = require(SD + '/dist/sim').Dex.mod('gen1');
const pool = require(SD + '/data/random-battles/gen1/data.json');

const byNum = list => list.filter(x => x.num >= 1).sort((a, b) => a.num - b.num).map(x => x.id);
const species = byNum(dex.species.all().filter(s => s.num <= 151 && !s.forme));
const moves = byNum(dex.moves.all().filter(m => m.num <= 165));

// Every set of moves randomSet() can return for one Pokémon, with its probability.
function moveSets(d) {
	const out = new Map();
	const add = (set, p) => {
		const key = [...set].sort((a, b) => moves.indexOf(a) - moves.indexOf(b)).join();
		out.set(key, (out.get(key) || 0) + p);
	};
	const fill = (set, rest, p) => {
		if (set.size >= 4 || !rest.length) return add(set, p);
		rest.forEach((m, i) => fill(new Set(set).add(m), rest.filter((_, j) => j !== i), p / rest.length));
	};
	const combo = d.comboMoves && d.comboMoves.length <= 4;
	for (const start of combo ? [d.comboMoves, []] : [[]]) {
		const exclusive = new Set(start).size < 4 && d.exclusiveMoves ? d.exclusiveMoves : [null];
		for (const m of exclusive) {
			const set = new Set(start);
			if (m) set.add(m);
			for (const e of d.essentialMoves || []) if (set.size < 4) set.add(e);
			fill(set, d.moves || [], (combo ? 0.5 : 1) / exclusive.length);
		}
	}
	return out;
}

// Showdown gives a set with no physical move the lowest Attack, and trims a Substitute user's HP.
function stats(sp, level, set) {
	const b = sp.baseStats;
	let hpEV = 255;
	if (set.includes('substitute')) {
		const hp = () => Math.floor((2 * b.hp + 30 + Math.floor(hpEV / 4) + 100) * level / 100 + 10);
		while (hpEV > 3 && hp() % 4 === 0) hpEV -= 4;
	}
	const physical = set.some(id => {
		const m = dex.moves.get(id);
		return m.category === 'Physical' && !m.damageCallback && !m.damage;
	});
	const weak = !physical && !set.includes('mimic') && !set.includes('transform');
	const stat = (base, iv, ev) => Math.floor((2 * base + iv + Math.floor(ev / 4)) * level / 100);
	return [stat(b.hp, 30, hpEV) + level + 10, stat(b.atk, weak ? 2 : 30, weak ? 0 : 255) + 5,
		stat(b.def, 30, 255) + 5, stat(b.spe, 30, 255) + 5, stat(b.spa, 30, 255) + 5];
}

// the attack types the team builder limits weaknesses to
const COMMON = ['Electric', 'Psychic', 'Water', 'Ice', 'Ground', 'Fire'];
const pokemon = {}, pp = {};
for (const id in pool) {
	const sp = dex.species.get(id), level = pool[id].level || 80;
	const sets = [...moveSets(pool[id])].map(([key, p]) => {
		const set = key.split(',');
		return { chance: +p.toFixed(12), stats: stats(sp, level, set), moves: set };
	});
	pokemon[id] = {
		level, types: sp.types,
		weak: COMMON.filter(t => dex.getImmunity(t, sp) && dex.getEffectiveness(t, sp) > 0),
		sets: sets.sort((a, b) => b.chance - a.chance),
	};
}

// [type, power, accuracy] of every move, and what each attack type does to each defending type
// where that is not plain damage
const moveData = {}, chart = {};
for (const id of moves) {
	const m = dex.moves.get(id);
	moveData[id] = [m.type, m.basePower, m.accuracy === true ? 100 : m.accuracy];
	pp[id] = Math.min(61, m.pp * 8 / 5);
}
// every species' types and base HP, Attack, Defense, Speed and Special
const dexTypes = {}, base = {};
for (const id of species) {
	const sp = dex.species.get(id), b = sp.baseStats;
	dexTypes[id] = sp.types, base[id] = [b.hp, b.atk, b.def, b.spe, b.spa];
}
const types = new Set(species.flatMap(id => dex.species.get(id).types));
for (const defender of types) {
	for (const [attack, taken] of Object.entries(dex.types.get(defender).damageTaken)) {
		if (taken && types.has(attack)) (chart[attack] ||= {})[defender] = [1, 2, 0.5, 0][taken];
	}
}

// one line per Pokémon keeps the file readable and its diffs small
const json = JSON.stringify;
const lines = Object.entries(pokemon).map(([id, p]) => `  ${json(id)}: ${json(p)}`);
fs.writeFileSync(__dirname + '/gen1_data.json', `{\n "species": ${json(species)},\n` +
	` "moves": ${json(moves)},\n "types": ${json(dexTypes)},\n "base": ${json(base)},\n` +
	` "pp": ${json(pp)},\n "moveData": ${json(moveData)},\n` +
	` "chart": ${json(chart)},\n "pokemon": {\n${lines.join(',\n')}\n }\n}\n`);
const sets = Object.values(pokemon).reduce((n, p) => n + p.sets.length, 0);
console.log(`gen1_data.json: ${lines.length} Pokémon, ${sets} sets`);
