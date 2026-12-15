// Turns folders of Gen 1 OU teams (Showdown's team files, like the ones Metamon publishes) into
// what the Player trains on:
//   node ou_teams.js <folder>... [--except <folder>...]
// A folder named twice counts twice. Teams that are also in a folder after --except are left
// out, so that they can test the Player.
// data/gen1ou_teams.bin gets every team Showdown accepts, as the engine stores it (six 24-byte
// Pokémon), then a quarter as many made-up teams: six Pokémon picked as often as people pick
// them, each with one of its sets. gen1ou_sets.json gets the sets each Pokémon is seen with most
// and how often, for the Player's guesses about the opponent.
'use strict';
const fs = require('fs'), path = require('path');
const SD = __dirname + '/pokemon-showdown/dist/sim';
const { Battle } = require(SD + '/battle');
const { Teams } = require(SD + '/teams');
const { TeamValidator } = require(SD + '/team-validator');
const validator = new TeamValidator('gen1ou');
const TYPES = ['Normal', 'Fighting', 'Flying', 'Poison', 'Ground', 'Rock', 'Bug', 'Ghost', 'Fire',
	'Water', 'Grass', 'Electric', 'Psychic', 'Ice', 'Dragon'];  // in the engine's order
const SETS = 24;  // sets to keep per Pokémon

function files(folder) {
	return fs.readdirSync(folder, { withFileTypes: true }).flatMap(f => {
		const full = path.join(folder, f.name);
		return f.isDirectory() ? files(full) : f.name.endsWith('_team') ? [full] : [];
	});
}

// One Pokémon as the engine stores it: stats, moves and PP, HP, status, species, types, level.
function bytes(p) {
	const b = Buffer.alloc(24), s = p.storedStats;
	[p.maxhp, s.atk, s.def, s.spe, s.spa].forEach((x, i) => b.writeUInt16LE(x, 2 * i));
	p.baseMoveSlots.forEach((m, i) => { b[10 + 2 * i] = p.battle.dex.moves.get(m.id).num, b[11 + 2 * i] = m.pp; });
	b.writeUInt16LE(p.maxhp, 18);
	const types = p.types.map(t => TYPES.indexOf(t));
	b[21] = p.species.num, b[22] = types[0] | types[types.length - 1] << 4, b[23] = p.level;
	return b;
}

const args = process.argv.slice(2);
const cut = args.includes('--except') ? args.indexOf('--except') : args.length;
const id = name => name.toLowerCase().replace(/[^a-z0-9]/g, '');
// a team whatever the order of its Pokémon and their moves
const key = team =>
	team.map(set => id(set.species) + ':' + set.moves.map(id).sort()).sort().join('|');
const load = file => Teams.import(fs.readFileSync(file, 'utf8'));
const kept = new Set(args.slice(cut + 1).flatMap(files).map(file => key(load(file))));

const teams = [], seen = {};  // seen[species][moves] = [times, its bytes]
let read = 0, out = 0;
for (const file of args.slice(0, cut).flatMap(files)) {
	const team = load(file);
	read++;
	if (team && kept.has(key(team))) {
		out++;
		continue;
	}
	// a team file that leaves the EVs out means all of them, as it does on the server
	for (const set of team || []) if (!Object.values(set.evs).some(Boolean)) delete set.evs;
	if (!team || team.length !== 6 || validator.validateTeam(team)) continue;
	const battle = new Battle({ formatid: 'gen1ou' });
	battle.setPlayer('p1', { team });
	const all = battle.p1.pokemon.map(bytes);
	teams.push(Buffer.concat(all));
	battle.p1.pokemon.forEach((p, i) => {
		const moves = p.baseMoveSlots.map(m => m.id).sort().join();
		const entry = (seen[p.species.id] ||= {})[moves] ||= [0, all[i]];
		entry[0]++;
	});
}

// The made-up teams. Each draw is in proportion to how often the Pokémon or the set was seen.
let state = 1;
const random = () => {  // mulberry32
	state = (state + 0x6D2B79F5) | 0;
	let t = Math.imul(state ^ (state >>> 15), 1 | state);
	t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
	return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
};
const draw = table => {  // table: [[key, weight]]
	let r = random() * table.reduce((sum, [, w]) => sum + w, 0);
	return (table.find(([, w]) => (r -= w) < 0) || table[table.length - 1])[0];
};
const species = Object.entries(seen).map(([id, sets]) =>
	[id, Object.values(sets).reduce((sum, [n]) => sum + n, 0)]);
const real = teams.length;
for (let i = 0; i < real / 4; i++) {
	const mine = new Set();
	while (mine.size < 6) mine.add(draw(species));
	teams.push(Buffer.concat([...mine].map(id =>
		seen[id][draw(Object.entries(seen[id]).map(([moves, [n]]) => [moves, n]))][1])));
}
fs.mkdirSync(__dirname + '/data', { recursive: true });
fs.writeFileSync(__dirname + '/data/gen1ou_teams.bin', Buffer.concat(teams));

// one line per Pokémon keeps the file readable and its diffs small
const lines = species.sort((a, b) => b[1] - a[1]).map(([id, total]) => {
	const sets = Object.entries(seen[id]).sort((a, b) => b[1][0] - a[1][0]).slice(0, SETS);
	return `  "${id}": ${JSON.stringify(sets.map(([moves, [n]]) => [+(n / total).toFixed(5), moves]))}`;
});
fs.writeFileSync(__dirname + '/gen1ou_sets.json', `{\n${lines.join(',\n')}\n}\n`);
console.log(`${read} files, ${out} left out, ${real} teams Showdown accepts, ` +
	`${teams.length - real} made up, ${species.length} Pokémon`);
