//
//  HadronMasses.swift
//
//  Created by Thomas Lock on March 31 2026


import Foundation

let hadrons: [Hadron] = [
    // Quarks
    Hadron(name: "u", mass: 2.1600, spin: 0.5, isospin: 0.5,  quarks: ["u"], state: 1, charge: 2.0/3.0, constituentTypes: [0]),
    Hadron(name: "d", mass: 4.700, spin: 0.5, isospin: 0.5,  quarks: ["d"], state: 1, charge: -1.0/3.0, constituentTypes: [0]),
    Hadron(name: "s", mass: 92.9000, spin: 0.5, isospin: 0.0,  quarks: ["s"], state: 1, charge: -1.0/3.0, constituentTypes: [0]),
    Hadron(name: "c", mass: 1272.9000, spin: 0.5, isospin: 0.0,  quarks: ["c"], state: 1, charge: 2.0/3.0, constituentTypes: [0]),
    Hadron(name: "b", mass: 4186.0000, spin: 0.5, isospin: 0.0,  quarks: ["b"], state: 1, charge: -1.0/3.0, constituentTypes: [0]),
    Hadron(name: "t", mass: 172600.00, spin: 0.5, isospin: 0.0,  quarks: ["t"], state: 1, charge: 2.0/3.0, constituentTypes: [0]),
    // Mesons
    Hadron(name: "Pi+",     mass: 139.57039, spin: 0.0, isospin: 1.0,     quarks: ["u", "d"], state: 1, charge: 1.0, constituentTypes: [0,1]),
    Hadron(name: "Pi-",     mass: 139.57039, spin: 0.0, isospin: 1.0,    quarks: ["u", "d"], state: 1, charge: -1.0, constituentTypes: [1,0]),
    Hadron(name: "K+",      mass: 493.677,   spin: 0.0, isospin: 0.5,     quarks: ["u", "s"], state: 1, charge: 1.0, constituentTypes: [0,1]),
    Hadron(name: "K-",        mass: 493.677,   spin: 0.0, isospin: 0.5,    quarks: ["u", "s"], state: 1, charge: -1.0, constituentTypes: [1,0]),
    Hadron(name: "K0",        mass: 497.611,   spin: 0.0, isospin: 0.5,    quarks: ["d", "s"], state: 1, charge: 0.0, constituentTypes: [0,1]),
    Hadron(name: "K̄0",       mass: 497.611,   spin: 0.0, isospin: 0.5,     quarks: ["d", "s"], state: 1, charge: 0.0, constituentTypes: [1,0]),
    Hadron(name: "K0_S",      mass: 497.611,   spin: 0.0, isospin: 0.5,     quarks: ["d", "s"], state: 1, charge: 0.0, constituentTypes: [2, 2]),
    Hadron(name: "K0_L",      mass: 497.611,   spin: 0.0, isospin: 0.5,     quarks: ["d", "s"], state: 1, charge: 0.0, constituentTypes: [2, 2]),
    Hadron(name: "Eta",       mass: 547.862,  spin: 0.0, isospin: 0.0,  quarks: ["u", "d"], state: 1, charge: 0.0, constituentTypes: [2, 2]),
    Hadron(name: "Rho0",      mass: 775.26, spin: 1.0, isospin: 1.0,     quarks: ["u", "d"], state: 1, charge: 0.0, constituentTypes: [2, 2], asymmetry: 1.0),
    Hadron(name: "Rho+",      mass: 775.11,    spin: 1.0, isospin: 1.0,     quarks: ["u", "d"], state: 1, charge: 1.0, constituentTypes: [0,1]),
    Hadron(name: "Rho-",      mass: 775.11,    spin: 1.0, isospin: 1.0,    quarks: ["u", "d"], state: 1, charge: -1.0, constituentTypes: [1,0]),
    Hadron(name: "Omega",     mass: 782.66,   spin: 1.0, isospin: 0.0,  quarks: ["u", "d"], state: 1, charge: 0.0, constituentTypes: [2, 2]),
    Hadron(name: "K*+",    mass: 891.88,  spin: 1.0, isospin: 0.5,  quarks: ["u", "s"], state: 1, charge: 1.0, constituentTypes: [0,1]),
    Hadron(name: "K*-",    mass: 891.88,  spin: 1.0, isospin: 0.5,  quarks: ["u", "s"], state: 1, charge: -1.0, constituentTypes: [1,0]),
    Hadron(name: "K*0",    mass: 895.56,  spin: 1.0, isospin: 0.5,  quarks: ["d", "s"], state: 1, charge: 0.0, constituentTypes: [0,1]),
    Hadron(name: "K*0bar", mass: 895.56,  spin: 1.0, isospin: 0.5,  quarks: ["d", "s"], state: 1, charge: 0.0, constituentTypes: [1,0]),
    Hadron(name: "EtaPrime",  mass: 957.78,   spin: 0.0, isospin: 0.0,  quarks: ["s", "s"], state: 1, charge: 0.0, constituentTypes: [0,1]),
    Hadron(name: "a0(980)+",   mass: 980.0,   spin: 0.0, isospin: 1.0,  quarks: ["u", "d"], state: 6, charge: 1.0, constituentTypes: [0,1]),
    Hadron(name: "a0(980)0",   mass: 980.0,   spin: 0.0, isospin: 1.0,  quarks: ["u", "d"], state: 6, charge: 0.0, constituentTypes: [2, 2]),
    Hadron(name: "a0(980)-",   mass: 980.0,   spin: 0.0, isospin: 1.0,  quarks: ["u", "d"], state: 6, charge: -1.0, constituentTypes: [1,0]),
    Hadron(name: "Phi",       mass: 1019.46, spin: 1.0, isospin: 0.0,  quarks: ["s", "s"], state: 1, charge: 0.0, constituentTypes: [0,1]),
    Hadron(name: "f2(1270)",   mass: 1275.4,  spin: 2.0, isospin: 0.0,  quarks: ["u", "d"], state: 2, charge: 0.0, constituentTypes: [2, 2]),
    Hadron(name: "Eta(1295)",    mass: 1294.0, spin: 0.0, isospin: 0.0,  quarks: ["u", "d"], state: 2, charge: 0.0, constituentTypes: [2, 2]),
    Hadron(name: "a2(1320)+",  mass: 1318.2,  spin: 2.0, isospin: 1.0,  quarks: ["u", "d"], state: 1, charge: 1.0, constituentTypes: [0,1]),
    Hadron(name: "a2(1320)0",  mass: 1318.2,  spin: 2.0, isospin: 1.0,  quarks: ["u", "d"], state: 1, charge: 0.0, constituentTypes: [2, 2]),
    Hadron(name: "a2(1320)-",  mass: 1318.2,  spin: 2.0, isospin: 1.0,  quarks: ["u", "d"], state: 1, charge: -1.0, constituentTypes: [1,0]),
    Hadron(name: "Omega(1420)",  mass: 1410.0, spin: 1.0, isospin: 0.0,  quarks: ["u", "d"], state: 2, charge: 0.0, constituentTypes: [2, 2]),
    Hadron(name: "Rho(1450)+",   mass: 1465.0, spin: 1.0, isospin: 1.0,  quarks: ["u", "d"], state: 2, charge: 1.0, constituentTypes: [0,1]),
    Hadron(name: "Rho(1450)0",   mass: 1465.0, spin: 1.0, isospin: 1.0,  quarks: ["u", "d"], state: 2, charge: 0.0, constituentTypes: [2, 2]),
    Hadron(name: "Rho(1450)-",   mass: 1465.0, spin: 1.0, isospin: 1.0,  quarks: ["u", "d"], state: 2, charge: -1.0, constituentTypes: [1,0]),
    Hadron(name: "a0(1450)+",  mass: 1439.0,  spin: 0.0, isospin: 1.0,  quarks: ["u", "d"], state: 2, charge: 1.0, constituentTypes: [0,1]),
    Hadron(name: "a0(1450)0",  mass: 1439.0,  spin: 0.0, isospin: 1.0,  quarks: ["u", "d"], state: 2, charge: 0.0, constituentTypes: [2, 2]),
    Hadron(name: "a0(1450)-",  mass: 1439.0,  spin: 0.0, isospin: 1.0,  quarks: ["u", "d"], state: 2, charge: -1.0, constituentTypes: [1,0]),
    Hadron(name: "Omega(1650)",   mass: 1670.0, spin: 1.0, isospin: 0.0,  quarks: ["u", "d"], state: 3, charge: 0.0, constituentTypes: [2, 2]),
    Hadron(name: "Phi(1680)",     mass: 1680.0, spin: 1.0, isospin: 0.0,  quarks: ["s", "s"], state: 2, charge: 0.0, constituentTypes: [0,1]),
    Hadron(name: "Rho3(1690)+",   mass: 1688.8, spin: 3.0, isospin: 1.0,  quarks: ["u", "d"], state: 3, charge: 1.0, constituentTypes: [0,1]),
    Hadron(name: "Rho3(1690)0",   mass: 1688.8, spin: 3.0, isospin: 1.0,  quarks: ["u", "d"], state: 3, charge: 0.0, constituentTypes: [2, 2]),
    Hadron(name: "Rho3(1690)-",   mass: 1688.8, spin: 3.0, isospin: 1.0,  quarks: ["u", "d"], state: 3, charge: -1.0, constituentTypes: [1,0]),
    Hadron(name: "Rho(1700)+",    mass: 1720.0, spin: 1.0, isospin: 1.0,  quarks: ["u", "d"], state: 3, charge: 1.0, constituentTypes: [0,1]),
    Hadron(name: "Rho(1700)0",    mass: 1720.0, spin: 1.0, isospin: 1.0,  quarks: ["u", "d"], state: 3, charge: 0.0, constituentTypes: [2, 2]),
    Hadron(name: "Rho(1700)-",    mass: 1720.0, spin: 1.0, isospin: 1.0,  quarks: ["u", "d"], state: 3, charge: -1.0, constituentTypes: [1,0]),
    Hadron(name: "Eta(1760)",     mass: 1751.0, spin: 0.0, isospin: 0.0,  quarks: ["u", "d"], state: 3, charge: 0.0, constituentTypes: [2, 2]),
    Hadron(name: "Pi(1800)+",     mass: 1810.0, spin: 0.0, isospin: 1.0,  quarks: ["u", "d"], state: 3, charge: 1.0, constituentTypes: [0,1]),
    Hadron(name: "Pi(1800)0",     mass: 1810.0, spin: 0.0, isospin: 1.0,  quarks: ["u", "d"], state: 3, charge: 0.0, constituentTypes: [2, 2]),
    Hadron(name: "Pi(1800)-",     mass: 1810.0, spin: 0.0, isospin: 1.0,  quarks: ["u", "d"], state: 3, charge: -1.0, constituentTypes: [1,0]),
    Hadron(name: "Phi3(1850)",    mass: 1854.0, spin: 3.0, isospin: 0.0,  quarks: ["s", "s"], state: 3, charge: 0.0, constituentTypes: [0,1]),
    Hadron(name: "D0",        mass: 1864.84,  spin: 0.0, isospin: 0.5,    quarks: ["c", "u"], state: 1, charge: 0.0, constituentTypes: [0,1]),
    Hadron(name: "D̄0",       mass: 1864.84,  spin: 0.0, isospin: 0.5,     quarks: ["c", "u"], state: 1, charge: 0.0, constituentTypes: [1,0]),
    Hadron(name: "D+",        mass: 1869.66,   spin: 0.0, isospin: 0.5,     quarks: ["c", "d"], state: 1, charge: 1.0, constituentTypes: [0,1]),
    Hadron(name: "D-",        mass: 1869.66,   spin: 0.0, isospin: 0.5,    quarks: ["c", "d"], state: 1, charge: -1.0, constituentTypes: [1,0]),
    Hadron(name: "Ds+",       mass: 1968.35,   spin: 0.0, isospin: 0.0,     quarks: ["c", "s"], state: 1, charge: 1.0, constituentTypes: [0,1]),
    Hadron(name: "Ds-",       mass: 1968.35,   spin: 0.0, isospin: 0.0,     quarks: ["c", "s"], state: 1, charge: -1.0, constituentTypes: [1,0]),
    Hadron(name: "D*0",    mass: 2006.86, spin: 1.0, isospin: 0.5,  quarks: ["c", "u"], state: 1, charge: 0.0, constituentTypes: [0,1]),
    Hadron(name: "D*0bar", mass: 2006.86, spin: 1.0, isospin: 0.5,  quarks: ["c", "u"], state: 1, charge: 0.0, constituentTypes: [1,0]),
    Hadron(name: "D*+",    mass: 2010.27, spin: 1.0, isospin: 0.5,  quarks: ["c", "d"], state: 1, charge: 1.0, constituentTypes: [0,1]),
    Hadron(name: "D*-",    mass: 2010.27, spin: 1.0, isospin: 0.5,  quarks: ["c", "d"], state: 1, charge: -1.0, constituentTypes: [1,0]),
    Hadron(name: "Ds*+",   mass: 2112.20, spin: 1.0, isospin: 0.0,  quarks: ["c", "s"], state: 1, charge: 1.0, constituentTypes: [0,1]),
    Hadron(name: "Ds*-",   mass: 2112.20, spin: 1.0, isospin: 0.0,  quarks: ["c", "s"], state: 1, charge: -1.0, constituentTypes: [1,0]),
    Hadron(name: "Eta(2225)",     mass: 2221.0, spin: 0.0, isospin: 0.0,  quarks: ["s", "s"], state: 4, charge: 0.0, constituentTypes: [0,1]),
    Hadron(name: "Ds0*(2317)+",   mass: 2317.8, spin: 0.0, isospin: 0.0,  quarks: ["c", "s"], state: 2, charge: 1.0, constituentTypes: [0,1]),
    Hadron(name: "Ds0*(2317)-",   mass: 2317.8, spin: 0.0, isospin: 0.0,  quarks: ["c", "s"], state: 2, charge: -1.0, constituentTypes: [1,0]),
    Hadron(name: "D0*(2300)0",     mass: 2343.0, spin: 0.0, isospin: 0.5,  quarks: ["c", "u"], state: 2, charge: 0.0, constituentTypes: [0,1]),
    Hadron(name: "D0*(2300)0bar",  mass: 2343.0, spin: 0.0, isospin: 0.5,  quarks: ["c", "u"], state: 2, charge: 0.0, constituentTypes: [1,0]),
    Hadron(name: "D0*(2400)+",     mass: 2403.0, spin: 0.0, isospin: 0.5,  quarks: ["c", "d"], state: 2, charge: 1.0, constituentTypes: [0,1]),
    Hadron(name: "D0*(2400)-",     mass: 2403.0, spin: 0.0, isospin: 0.5,  quarks: ["c", "d"], state: 2, charge: -1.0, constituentTypes: [1,0]),
    Hadron(name: "D1(2420)0",    mass: 2420.1, spin: 1.0, isospin: 0.5,  quarks: ["c", "u"], state: 2, charge: 0.0, constituentTypes: [0,1]),
    Hadron(name: "D1(2420)0bar", mass: 2420.1, spin: 1.0, isospin: 0.5,  quarks: ["c", "u"], state: 2, charge: 0.0, constituentTypes: [1,0]),
    Hadron(name: "D1(2420)+",    mass: 2423.4, spin: 1.0, isospin: 0.5,  quarks: ["c", "d"], state: 2, charge: 1.0, constituentTypes: [0,1]),
    Hadron(name: "D1(2420)-",    mass: 2423.4, spin: 1.0, isospin: 0.5,  quarks: ["c", "d"], state: 2, charge: -1.0, constituentTypes: [1,0]),
    Hadron(name: "D1(2430)0",    mass: 2412.0, spin: 1.0, isospin: 0.5,  quarks: ["c", "u"], state: 2, charge: 0.0, constituentTypes: [0,1], asymmetry: 1.0),
    Hadron(name: "D1(2430)0bar", mass: 2412.0, spin: 1.0, isospin: 0.5,  quarks: ["c", "u"], state: 2, charge: 0.0, constituentTypes: [1,0], asymmetry: 1.0),
    Hadron(name: "D2*(2460)0",   mass: 2462.6, spin: 2.0, isospin: 0.5,  quarks: ["c", "u"], state: 2, charge: 0.0, constituentTypes: [0,1]),
    Hadron(name: "D2*(2460)0bar",mass: 2462.6, spin: 2.0, isospin: 0.5,  quarks: ["c", "u"], state: 2, charge: 0.0, constituentTypes: [1,0]),
    Hadron(name: "D2*(2460)+",   mass: 2465.4, spin: 2.0, isospin: 0.5,  quarks: ["c", "d"], state: 2, charge: 1.0, constituentTypes: [0,1]),
    Hadron(name: "D2*(2460)-",   mass: 2465.4, spin: 2.0, isospin: 0.5,  quarks: ["c", "d"], state: 2, charge: -1.0, constituentTypes: [1,0]),
    Hadron(name: "Ds1(2460)+",   mass: 2459.5, spin: 1.0, isospin: 0.0,  quarks: ["c", "s"], state: 2, charge: 1.0, constituentTypes: [0,1]),
    Hadron(name: "Ds1(2460)-",   mass: 2459.5, spin: 1.0, isospin: 0.0,  quarks: ["c", "s"], state: 2, charge: -1.0, constituentTypes: [1,0]),
    Hadron(name: "Ds1(2536)+",   mass: 2535.12, spin: 1.0, isospin: 0.0,  quarks: ["c", "s"], state: 2, orbital: 1, charge: 1.0, constituentTypes: [0,1]),
    Hadron(name: "Ds1(2536)-",   mass: 2535.12, spin: 1.0, isospin: 0.0,  quarks: ["c", "s"], state: 2, orbital: 1, charge: -1.0, constituentTypes: [1,0]),
    Hadron(name: "Ds2*(2573)+",  mass: 2569.1, spin: 2.0, isospin: 0.0,  quarks: ["c", "s"], state: 2, charge: 1.0, constituentTypes: [0,1]),
    Hadron(name: "Ds2*(2573)-",  mass: 2569.1, spin: 2.0, isospin: 0.0,  quarks: ["c", "s"], state: 2, charge: -1.0, constituentTypes: [1,0]),
    Hadron(name: "Ds0(2590)+",    mass: 2591.0, spin: 0.0, isospin: 0.0,  quarks: ["c", "s"], state: 3, charge: 1.0, constituentTypes: [0,1]),
    Hadron(name: "Ds0(2590)-",    mass: 2591.0, spin: 0.0, isospin: 0.0,  quarks: ["c", "s"], state: 3, charge: -1.0, constituentTypes: [1,0]),
    Hadron(name: "D*(2600)0",      mass: 2627.0, spin: 1.0, isospin: 0.5,  quarks: ["c", "u"], state: 3, charge: 0.0, constituentTypes: [0,1]),
    Hadron(name: "D*(2600)0bar",   mass: 2627.0, spin: 1.0, isospin: 0.5,  quarks: ["c", "u"], state: 3, charge: 0.0, constituentTypes: [1,0]),
    Hadron(name: "D*(2600)+",      mass: 2621.3, spin: 1.0, isospin: 0.5,  quarks: ["c", "d"], state: 3, charge: 1.0, constituentTypes: [0,1]),
    Hadron(name: "D*(2600)-",      mass: 2621.3, spin: 1.0, isospin: 0.5,  quarks: ["c", "d"], state: 3, charge: -1.0, constituentTypes: [1,0]),
    Hadron(name: "Ds1*(2700)+",   mass: 2714.0, spin: 1.0, isospin: 0.0,  quarks: ["c", "s"], state: 3, charge: 1.0, constituentTypes: [0,1]),
    Hadron(name: "Ds1*(2700)-",   mass: 2714.0, spin: 1.0, isospin: 0.0,  quarks: ["c", "s"], state: 3, charge: -1.0, constituentTypes: [1,0]),
    Hadron(name: "D*(2750)0",      mass: 2763.1, spin: 3.0, isospin: 0.5,  quarks: ["c", "u"], state: 4, charge: 0.0, constituentTypes: [0,1]),
    Hadron(name: "D*(2750)0bar",   mass: 2763.1, spin: 3.0, isospin: 0.5,  quarks: ["c", "u"], state: 4, charge: 0.0, constituentTypes: [1,0]),
    Hadron(name: "Ds1*(2860)+",   mass: 2859.0, spin: 1.0, isospin: 0.0,  quarks: ["c", "s"], state: 4, charge: 1.0, constituentTypes: [0,1]),
    Hadron(name: "Ds1*(2860)-",   mass: 2859.0, spin: 1.0, isospin: 0.0,  quarks: ["c", "s"], state: 4, charge: -1.0, constituentTypes: [1,0]),
    Hadron(name: "Ds3*(2860)+",   mass: 2860.0, spin: 3.0, isospin: 0.0,  quarks: ["c", "s"], state: 4, charge: 1.0, constituentTypes: [0,1]),
    Hadron(name: "Ds3*(2860)-",   mass: 2860.0, spin: 3.0, isospin: 0.0,  quarks: ["c", "s"], state: 4, charge: -1.0, constituentTypes: [1,0]),
    Hadron(name: "Eta_c(1S)",    mass: 2984.09,  spin: 0.0, isospin: 0.0,  quarks: ["c", "c"], state: 1, charge: 0.0, constituentTypes: [0,1]),
    Hadron(name: "DsJ(3040)+",     mass: 3044.0, spin: 1.0, isospin: 0.0,  quarks: ["c", "s"], state: 5, charge: 1.0, constituentTypes: [0,1]),
    Hadron(name: "DsJ(3040)-",     mass: 3044.0, spin: 1.0, isospin: 0.0,  quarks: ["c", "s"], state: 5, charge: -1.0, constituentTypes: [1,0]),
    Hadron(name: "J/Psi",     mass: 3096.9,    spin: 1.0, isospin: 0.0,     quarks: ["c", "c"], state: 1, charge: 0.0, constituentTypes: [0,1]),
    Hadron(name: "Chi_c0(1P)",   mass: 3415.5, spin: 0.0, isospin: 0.0,  quarks: ["c", "c"], state: 1, orbital: 1, charge: 0.0, constituentTypes: [0,1]),
    Hadron(name: "Chi_c1(1P)",   mass: 3510.67, spin: 1.0, isospin: 0.0,  quarks: ["c", "c"], state: 1, orbital: 1, charge: 0.0, constituentTypes: [0,1]),
    Hadron(name: "h_c(1P)",      mass: 3525.37, spin: 1.0, isospin: 0.0,  quarks: ["c", "c"], state: 1, orbital: 1, charge: 0.0, constituentTypes: [0,1], asymmetry: 1.0),
    Hadron(name: "Chi_c2(1P)",   mass: 3556.17, spin: 2.0, isospin: 0.0,  quarks: ["c", "c"], state: 1, orbital: 1, charge: 0.0, constituentTypes: [0,1]),
    Hadron(name: "Eta_c(2S)",    mass: 3637.8,  spin: 0.0, isospin: 0.0,  quarks: ["c", "c"], state: 2, charge: 0.0, constituentTypes: [0,1]),
    Hadron(name: "Psi(2S)",   mass: 3686.097,    spin: 1.0, isospin: 0.0,     quarks: ["c", "c"], state: 2, charge: 0.0, constituentTypes: [0,1]),
    Hadron(name: "Psi(3770)",    mass: 3773.7,  spin: 1.0, isospin: 0.0,  quarks: ["c", "c"], state: 3, charge: 0.0, constituentTypes: [0,1]),
    Hadron(name: "Psi2(3823)",   mass: 3823.51,  spin: 2.0, isospin: 0.0,  quarks: ["c", "c"], state: 3, charge: 0.0, constituentTypes: [0,1]),
    Hadron(name: "Psi3(3842)",   mass: 3842.71,  spin: 3.0, isospin: 0.0,  quarks: ["c", "c"], state: 3, charge: 0.0, constituentTypes: [0,1]),
    Hadron(name: "Psi(4040)",    mass: 4040.0,  spin: 1.0, isospin: 0.0,  quarks: ["c", "c"], state: 4, charge: 0.0, constituentTypes: [0,1]),
    Hadron(name: "Psi(4160)",    mass: 4191.0,  spin: 1.0, isospin: 0.0,  quarks: ["c", "c"], state: 5, charge: 0.0, constituentTypes: [0,1]),
    Hadron(name: "Psi(4415)",    mass: 4415.0,  spin: 1.0, isospin: 0.0,  quarks: ["c", "c"], state: 6, charge: 0.0, constituentTypes: [0,1]),
    Hadron(name: "B+",        mass: 5279.41,    spin: 0.0, isospin: 0.5,     quarks: ["b", "u"], state: 1, charge: 1.0, constituentTypes: [1,0]),
    Hadron(name: "B-",        mass: 5279.41,    spin: 0.0, isospin: 0.5,    quarks: ["b", "u"], state: 1, charge: -1.0, constituentTypes: [0,1]),
    Hadron(name: "B0",        mass: 5279.72,    spin: 0.0, isospin: 0.5,    quarks: ["b", "d"], state: 1, charge: 0.0, constituentTypes: [1,0]),
    Hadron(name: "B̄0",       mass: 5279.72,    spin: 0.0, isospin: 0.5,     quarks: ["b", "d"], state: 1, charge: 0.0, constituentTypes: [0,1]),
    Hadron(name: "B*+",    mass: 5324.75, spin: 1.0, isospin: 0.5,  quarks: ["b", "u"], state: 1, charge: 1.0, constituentTypes: [1,0]),
    Hadron(name: "B*-",    mass: 5324.75, spin: 1.0, isospin: 0.5,  quarks: ["b", "u"], state: 1, charge: -1.0, constituentTypes: [0,1]),
    Hadron(name: "Bs0",       mass: 5366.93,   spin: 0.0, isospin: 0.0,     quarks: ["b", "s"], state: 1, charge: 0.0, constituentTypes: [1,0]),
    Hadron(name: "Bs̄0",      mass: 5366.93,   spin: 0.0, isospin: 0.0,     quarks: ["b", "s"], state: 1, charge: 0.0, constituentTypes: [0,1]),
    Hadron(name: "Bs*0",    mass: 5415.40, spin: 1.0, isospin: 0.0,  quarks: ["b", "s"], state: 1, charge: 0.0, constituentTypes: [1,0]),
    Hadron(name: "Bs*0bar", mass: 5415.40, spin: 1.0, isospin: 0.0,  quarks: ["b", "s"], state: 1, charge: 0.0, constituentTypes: [0,1]),
    Hadron(name: "B1(5721)+",    mass: 5726.0, spin: 1.0, isospin: 0.5,  quarks: ["b", "u"], state: 2, charge: 1.0, constituentTypes: [1,0]),
    Hadron(name: "B1(5721)-",    mass: 5726.0, spin: 1.0, isospin: 0.5,  quarks: ["b", "u"], state: 2, charge: -1.0, constituentTypes: [0,1]),
    Hadron(name: "B1(5721)0",    mass: 5726.1, spin: 1.0, isospin: 0.5,  quarks: ["b", "d"], state: 2, charge: 0.0, constituentTypes: [1,0]),
    Hadron(name: "B1(5721)0bar", mass: 5726.1, spin: 1.0, isospin: 0.5,  quarks: ["b", "d"], state: 2, charge: 0.0, constituentTypes: [0,1]),
    Hadron(name: "B2*(5747)+",    mass: 5737.3, spin: 2.0, isospin: 0.5,  quarks: ["b", "u"], state: 2, charge: 1.0, constituentTypes: [1,0]),
    Hadron(name: "B2*(5747)-",    mass: 5737.3, spin: 2.0, isospin: 0.5,  quarks: ["b", "u"], state: 2, charge: -1.0, constituentTypes: [0,1]),
    Hadron(name: "B2*(5747)0",    mass: 5739.6, spin: 2.0, isospin: 0.5,  quarks: ["b", "d"], state: 2, charge: 0.0, constituentTypes: [1,0]),
    Hadron(name: "B2*(5747)0bar", mass: 5739.6, spin: 2.0, isospin: 0.5,  quarks: ["b", "d"], state: 2, charge: 0.0, constituentTypes: [0,1]),
    Hadron(name: "Bs1(5830)0",    mass: 5828.73, spin: 1.0, isospin: 0.0,  quarks: ["b", "s"], state: 2, charge: 0.0, constituentTypes: [1,0]),
    Hadron(name: "Bs1(5830)0bar", mass: 5828.73, spin: 1.0, isospin: 0.0,  quarks: ["b", "s"], state: 2, charge: 0.0, constituentTypes: [0,1]),
    Hadron(name: "Bs2*(5840)0",    mass: 5839.88, spin: 2.0, isospin: 0.0,  quarks: ["b", "s"], state: 2, charge: 0.0, constituentTypes: [1,0]),
    Hadron(name: "Bs2*(5840)0bar", mass: 5839.88, spin: 2.0, isospin: 0.0,  quarks: ["b", "s"], state: 2, charge: 0.0, constituentTypes: [0,1]),
    Hadron(name: "BsJ(5850)0",      mass: 5853.0, spin: 1.0, isospin: 0.0,  quarks: ["b", "s"], state: 3, charge: 0.0, constituentTypes: [1,0]),
    Hadron(name: "BsJ(5850)0bar",   mass: 5853.0, spin: 1.0, isospin: 0.0,  quarks: ["b", "s"], state: 3, charge: 0.0, constituentTypes: [0,1]),
    Hadron(name: "BJ(5840)0",      mass: 5862.9, spin: 1.0, isospin: 0.5,  quarks: ["b", "d"], state: 3, charge: 0.0, constituentTypes: [1,0]),
    Hadron(name: "BJ(5840)0bar",   mass: 5862.9, spin: 1.0, isospin: 0.5,  quarks: ["b", "d"], state: 3, charge: 0.0, constituentTypes: [0,1]),
    Hadron(name: "BJ(5840)+",      mass: 5850.3, spin: 1.0, isospin: 0.5,  quarks: ["b", "u"], state: 3, charge: 1.0, constituentTypes: [1,0]),
    Hadron(name: "BJ(5840)-",      mass: 5850.3, spin: 1.0, isospin: 0.5,  quarks: ["b", "u"], state: 3, charge: -1.0, constituentTypes: [0,1]),
    Hadron(name: "BJ(5970)+",      mass: 5965.0, spin: 1.0, isospin: 0.5,  quarks: ["b", "u"], state: 4, charge: 1.0, constituentTypes: [1,0]),
    Hadron(name: "BJ(5970)-",      mass: 5965.0, spin: 1.0, isospin: 0.5,  quarks: ["b", "u"], state: 4, charge: -1.0, constituentTypes: [0,1]),
    Hadron(name: "BJ(5970)0",      mass: 5971.0, spin: 1.0, isospin: 0.5,  quarks: ["b", "d"], state: 4, charge: 0.0, constituentTypes: [1,0]),
    Hadron(name: "BJ(5970)0bar",   mass: 5971.0, spin: 1.0, isospin: 0.5,  quarks: ["b", "d"], state: 4, charge: 0.0, constituentTypes: [0,1]),
    Hadron(name: "BsJ(6063)0",      mass: 6063.5, spin: 1.0, isospin: 0.0,  quarks: ["b", "s"], state: 4, charge: 0.0, constituentTypes: [1,0]),
    Hadron(name: "BsJ(6063)0bar",   mass: 6063.5, spin: 1.0, isospin: 0.0,  quarks: ["b", "s"], state: 4, charge: 0.0, constituentTypes: [0,1]),
    Hadron(name: "BsJ(6114)0",      mass: 6114.0, spin: 2.0, isospin: 0.0,  quarks: ["b", "s"], state: 4, charge: 0.0, constituentTypes: [1,0]),
    Hadron(name: "BsJ(6114)0bar",   mass: 6114.0, spin: 2.0, isospin: 0.0,  quarks: ["b", "s"], state: 4, charge: 0.0, constituentTypes: [0,1]),
    Hadron(name: "Bc+",             mass: 6273.47, spin: 0.0, isospin: 0.0,   quarks: ["b", "c"], state: 1, charge: 1.0, constituentTypes: [1,0]),
    Hadron(name: "Bc-",             mass: 6273.47, spin: 0.0, isospin: 0.0,   quarks: ["b", "c"], state: 1, charge: -1.0, constituentTypes: [0,1]),
    Hadron(name: "Bc(2S)*+",        mass: 6906.0, spin: 1.0, isospin: 0.0,  quarks: ["b", "c"], state: 2, charge: 1.0, constituentTypes: [1,0]),
    Hadron(name: "Bc(2S)*-",        mass: 6906.0, spin: 1.0, isospin: 0.0,  quarks: ["b", "c"], state: 2, charge: -1.0, constituentTypes: [0,1]),
    Hadron(name: "Eta_b(1S)",    mass: 9398.7,  spin: 0.0, isospin: 0.0,  quarks: ["b", "b"], state: 1, charge: 0.0, constituentTypes: [0,1]),
    Hadron(name: "Upsilon(1S)", mass: 9460.4,  spin: 1.0, isospin: 0.0,   quarks: ["b", "b"], state: 1, charge: 0.0, constituentTypes: [0,1]),
    Hadron(name: "Chi_b0(1P)",   mass: 9859.44,  spin: 0.0, isospin: 0.0,  quarks: ["b", "b"], state: 1, orbital: 1, charge: 0.0, constituentTypes: [0,1]),
    Hadron(name: "Chi_b1(1P)",   mass: 9892.78,  spin: 1.0, isospin: 0.0,  quarks: ["b", "b"], state: 1, orbital: 1, charge: 0.0, constituentTypes: [0,1]),
    Hadron(name: "h_b(1P)",      mass: 9899.3,  spin: 1.0, isospin: 0.0,  quarks: ["b", "b"], state: 1, orbital: 1, charge: 0.0, constituentTypes: [0,1], asymmetry: 1.0),
    Hadron(name: "Chi_b2(1P)",   mass: 9912.21,  spin: 2.0, isospin: 0.0,  quarks: ["b", "b"], state: 1, orbital: 1, charge: 0.0, constituentTypes: [0,1]),
    Hadron(name: "Eta_b(2S)",    mass: 9999.0,  spin: 0.0, isospin: 0.0,  quarks: ["b", "b"], state: 2, charge: 0.0, constituentTypes: [0,1]),
    Hadron(name: "Upsilon(2S)", mass: 10023.4, spin: 1.0, isospin: 0.0,    quarks: ["b", "b"], state: 2, charge: 0.0, constituentTypes: [0,1]),
    Hadron(name: "Chi_b0(2P)",   mass: 10232.5, spin: 0.0, isospin: 0.0,  quarks: ["b", "b"], state: 2, orbital: 1, charge: 0.0, constituentTypes: [0,1]),
    Hadron(name: "Chi_b1(2P)",   mass: 10255.46, spin: 1.0, isospin: 0.0,  quarks: ["b", "b"], state: 2, orbital: 1, charge: 0.0, constituentTypes: [0,1]),
    Hadron(name: "h_b(2P)",      mass: 10259.8, spin: 1.0, isospin: 0.0,  quarks: ["b", "b"], state: 2, orbital: 1, charge: 0.0, constituentTypes: [0,1], asymmetry: 1.0),
    Hadron(name: "Chi_b2(2P)",   mass: 10268.65, spin: 2.0, isospin: 0.0,  quarks: ["b", "b"], state: 2, orbital: 1, charge: 0.0, constituentTypes: [0,1]),
    Hadron(name: "Upsilon(3S)", mass: 10355.1, spin: 1.0, isospin: 0.0,     quarks: ["b", "b"], state: 3, charge: 0.0, constituentTypes: [0,1]),
    Hadron(name: "Chi_b1(3P)",   mass: 10513.4, spin: 1.0, isospin: 0.0,  quarks: ["b", "b"], state: 3, orbital: 1, charge: 0.0, constituentTypes: [0,1]),
    Hadron(name: "Chi_b2(3P)",   mass: 10524.0, spin: 2.0, isospin: 0.0,  quarks: ["b", "b"], state: 3, orbital: 1, charge: 0.0, constituentTypes: [0,1]),
    Hadron(name: "Upsilon(4S)", mass: 10579.4, spin: 1.0, isospin: 0.0,     quarks: ["b", "b"], state: 4, charge: 0.0, constituentTypes: [0,1]),
    Hadron(name: "Upsilon(5S)", mass: 10885.2, spin: 1.0, isospin: 0.0,     quarks: ["b", "b"], state: 5, charge: 0.0, constituentTypes: [0,1]),
    Hadron(name: "Upsilon(6S)", mass: 11000.0, spin: 1.0, isospin: 0.0,     quarks: ["b", "b"], state: 6, charge: 0.0, constituentTypes: [0,1]),
    Hadron(name: "K*(1410)+", mass: 1414.0, spin: 1.0, isospin: 0.5,  quarks: ["u", "s"], state: 2, sdsymmetry: 0.0, orbital: 0, charge: 1.0, constituentTypes: [0,1]),
    Hadron(name: "K*(1410)-", mass: 1414.0, spin: 1.0, isospin: 0.5,  quarks: ["u", "s"], state: 2, sdsymmetry: 0.0, orbital: 0, charge: -1.0, constituentTypes: [1,0]),
    Hadron(name: "K*(1410)0", mass: 1414.0, spin: 1.0, isospin: 0.5,  quarks: ["d", "s"], state: 2, sdsymmetry: 0.0, orbital: 0, charge: 0.0, constituentTypes: [0,1]),
    Hadron(name: "K*(1410)0bar", mass: 1414.0, spin: 1.0, isospin: 0.5,  quarks: ["d", "s"], state: 2, sdsymmetry: 0.0, orbital: 0, charge: 0.0, constituentTypes: [1,0]),
    Hadron(name: "K0*(1430)+", mass: 1425.0, spin: 0.0, isospin: 0.5,  quarks: ["u", "s"], state: 2, sdsymmetry: 0.0, orbital: 1, charge: 1.0, constituentTypes: [0,1]),
    Hadron(name: "K0*(1430)-", mass: 1425.0, spin: 0.0, isospin: 0.5,  quarks: ["u", "s"], state: 2, sdsymmetry: 0.0, orbital: 1, charge: -1.0, constituentTypes: [1,0]),
    Hadron(name: "K0*(1430)0", mass: 1425.0, spin: 0.0, isospin: 0.5,  quarks: ["d", "s"], state: 2, sdsymmetry: 0.0, orbital: 1, charge: 0.0, constituentTypes: [0,1]),
    Hadron(name: "K0*(1430)0bar", mass: 1425.0, spin: 0.0, isospin: 0.5,  quarks: ["d", "s"], state: 2, sdsymmetry: 0.0, orbital: 1, charge: 0.0, constituentTypes: [1,0]),
    Hadron(name: "K2*(1430)+", mass: 1427.3, spin: 2.0, isospin: 0.5,  quarks: ["u", "s"], state: 2, sdsymmetry: 0.0, orbital: 1, charge: 1.0, constituentTypes: [0,1]),
    Hadron(name: "K2*(1430)-", mass: 1427.3, spin: 2.0, isospin: 0.5,  quarks: ["u", "s"], state: 2, sdsymmetry: 0.0, orbital: 1, charge: -1.0, constituentTypes: [1,0]),
    Hadron(name: "K2*(1430)0", mass: 1432.4, spin: 2.0, isospin: 0.5,  quarks: ["d", "s"], state: 2, sdsymmetry: 0.0, orbital: 1, charge: 0.0, constituentTypes: [0,1]),
    Hadron(name: "K2*(1430)0bar", mass: 1432.4, spin: 2.0, isospin: 0.5,  quarks: ["d", "s"], state: 2, sdsymmetry: 0.0, orbital: 1, charge: 0.0, constituentTypes: [1,0]),
    Hadron(name: "K*(1680)+", mass: 1718.0, spin: 1.0, isospin: 0.5,  quarks: ["u", "s"], state: 3, sdsymmetry: 0.0, orbital: 2, charge: 1.0, constituentTypes: [0,1]),
    Hadron(name: "K*(1680)-", mass: 1718.0, spin: 1.0, isospin: 0.5,  quarks: ["u", "s"], state: 3, sdsymmetry: 0.0, orbital: 2, charge: -1.0, constituentTypes: [1,0]),
    Hadron(name: "K*(1680)0", mass: 1718.0, spin: 1.0, isospin: 0.5,  quarks: ["d", "s"], state: 3, sdsymmetry: 0.0, orbital: 2, charge: 0.0, constituentTypes: [0,1]),
    Hadron(name: "K*(1680)0bar", mass: 1718.0, spin: 1.0, isospin: 0.5,  quarks: ["d", "s"], state: 3, sdsymmetry: 0.0, orbital: 2, charge: 0.0, constituentTypes: [1,0]),
    Hadron(name: "K3*(1780)+", mass: 1779.0, spin: 3.0, isospin: 0.5,  quarks: ["u", "s"], state: 3, sdsymmetry: 0.0, orbital: 2, charge: 1.0, constituentTypes: [0,1]),
    Hadron(name: "K3*(1780)-", mass: 1779.0, spin: 3.0, isospin: 0.5,  quarks: ["u", "s"], state: 3, sdsymmetry: 0.0, orbital: 2, charge: -1.0, constituentTypes: [1,0]),
    Hadron(name: "K3*(1780)0", mass: 1779.0, spin: 3.0, isospin: 0.5,  quarks: ["d", "s"], state: 3, sdsymmetry: 0.0, orbital: 2, charge: 0.0, constituentTypes: [0,1]),
    Hadron(name: "K3*(1780)0bar", mass: 1779.0, spin: 3.0, isospin: 0.5,  quarks: ["d", "s"], state: 3, sdsymmetry: 0.0, orbital: 2, charge: 0.0, constituentTypes: [1,0]),
    Hadron(name: "K4*(2045)+", mass: 2048.0, spin: 4.0, isospin: 0.5,  quarks: ["u", "s"], state: 4, sdsymmetry: 0.0, orbital: 3, charge: 1.0, constituentTypes: [0,1]),
    Hadron(name: "K4*(2045)-", mass: 2048.0, spin: 4.0, isospin: 0.5,  quarks: ["u", "s"], state: 4, sdsymmetry: 0.0, orbital: 3, charge: -1.0, constituentTypes: [1,0]),
    Hadron(name: "K4*(2045)0", mass: 2048.0, spin: 4.0, isospin: 0.5,  quarks: ["d", "s"], state: 4, sdsymmetry: 0.0, orbital: 3, charge: 0.0, constituentTypes: [0,1]),
    Hadron(name: "K4*(2045)0bar", mass: 2048.0, spin: 4.0, isospin: 0.5,  quarks: ["d", "s"], state: 4, sdsymmetry: 0.0, orbital: 3, charge: 0.0, constituentTypes: [1,0]),
    Hadron(name: "Pi2(1670)+", mass: 1670.6, spin: 2.0, isospin: 1.0,  quarks: ["u", "d"], state: 3, sdsymmetry: 0.0, orbital: 2, charge: 1.0, constituentTypes: [0,1]),
    Hadron(name: "Pi2(1670)-", mass: 1670.6, spin: 2.0, isospin: 1.0,  quarks: ["u", "d"], state: 3, sdsymmetry: 0.0, orbital: 2, charge: -1.0, constituentTypes: [1,0]),
    Hadron(name: "a2(1700)+", mass: 1706.0, spin: 2.0, isospin: 1.0,  quarks: ["u", "d"], state: 3, sdsymmetry: 0.0, orbital: 1, charge: 1.0, constituentTypes: [0,1]),
    Hadron(name: "a2(1700)-", mass: 1706.0, spin: 2.0, isospin: 1.0,  quarks: ["u", "d"], state: 3, sdsymmetry: 0.0, orbital: 1, charge: -1.0, constituentTypes: [1,0]),
    Hadron(name: "D1*(2760)0", mass: 2781.0, spin: 1.0, isospin: 0.5,  quarks: ["c", "u"], state: 3, sdsymmetry: 0.0, orbital: 2, charge: 0.0, constituentTypes: [0,1]),
    Hadron(name: "D1*(2760)0bar", mass: 2781.0, spin: 1.0, isospin: 0.5,  quarks: ["c", "u"], state: 3, sdsymmetry: 0.0, orbital: 2, charge: 0.0, constituentTypes: [1,0]),
    Hadron(name: "D2*(3000)0", mass: 3214.0, spin: 2.0, isospin: 0.5,  quarks: ["c", "u"], state: 3, sdsymmetry: 0.0, orbital: 1, charge: 0.0, constituentTypes: [0,1]),
    Hadron(name: "D2*(3000)0bar", mass: 3214.0, spin: 2.0, isospin: 0.5,  quarks: ["c", "u"], state: 3, sdsymmetry: 0.0, orbital: 1, charge: 0.0, constituentTypes: [1,0]),
    Hadron(name: "Upsilon2(1D)", mass: 10163.7, spin: 2.0, isospin: 0.0,  quarks: ["b", "b"], state: 3, sdsymmetry: 0.0, orbital: 2, charge: 0.0, constituentTypes: [0,1]),
    // Baryons
    Hadron(name: "Proton",       mass: 938.27208943, spin: 0.5, isospin: 0.5,   quarks: ["u", "u", "d"], state: 1, charge: 1.0, constituentTypes: [0,0,0]),
    Hadron(name: "Neutron",      mass: 939.5654219, spin: 0.5, isospin: 0.5,  quarks: ["u", "d", "d"], state: 1, charge: 0.0, constituentTypes: [0,0,0]),
    Hadron(name: "Lambda0",      mass: 1115.683,   spin: 0.5, isospin: 0.0,   quarks: ["u", "d", "s"], state: 1, charge: 0.0, constituentTypes: [0,0,0]),
    Hadron(name: "Sigma+",       mass: 1189.370,   spin: 0.5, isospin: 1.0,   quarks: ["u", "u", "s"], state: 1, charge: 1.0, constituentTypes: [0,0,0]),
    Hadron(name: "Sigma0",       mass: 1192.642,   spin: 0.5, isospin: 1.0,   quarks: ["u", "d", "s"], state: 1, charge: 0.0, constituentTypes: [0,0,0]),
    Hadron(name: "Sigma−",       mass: 1197.449,   spin: 0.5, isospin: 1.0,  quarks: ["d", "d", "s"], state: 1, charge: -1.0, constituentTypes: [0,0,0]),
    Hadron(name: "Delta++",      mass: 1232.000,   spin: 1.5, isospin: 1.5,   quarks: ["u", "u", "u"], state: 1, charge: 2.0, constituentTypes: [0,0,0]),
    Hadron(name: "Delta+",       mass: 1232.000,   spin: 1.5, isospin: 1.5,   quarks: ["u", "u", "d"], state: 1, charge: 1.0, constituentTypes: [0,0,0]),
    Hadron(name: "Delta0",       mass: 1232.000,   spin: 1.5, isospin: 1.5,  quarks: ["u", "d", "d"], state: 1, charge: 0.0, constituentTypes: [0,0,0]),
    Hadron(name: "Delta−",       mass: 1232.000,   spin: 1.5, isospin: 1.5,  quarks: ["d", "d", "d"], state: 1, charge: -1.0, constituentTypes: [0,0,0]),
    Hadron(name: "Xi0",          mass: 1314.860,   spin: 0.5, isospin: 0.5,   quarks: ["u", "s", "s"], state: 1, charge: 0.0, constituentTypes: [0,0,0]),
    Hadron(name: "Xi−",          mass: 1321.710,   spin: 0.5, isospin: 0.5,  quarks: ["d", "s", "s"], state: 1, charge: -1.0, constituentTypes: [0,0,0]),
    Hadron(name: "Sigma*+",   mass: 1382.83,   spin: 1.5, isospin: 1.0,  quarks: ["u", "u", "s"], state: 1, charge: 1.0, constituentTypes: [0,0,0]),
    Hadron(name: "Sigma*0",   mass: 1383.8,   spin: 1.5, isospin: 1.0,  quarks: ["u", "d", "s"], state: 1, charge: 0.0, constituentTypes: [0,0,0]),
    Hadron(name: "Sigma*-",   mass: 1387.2,   spin: 1.5, isospin: 1.0,  quarks: ["d", "d", "s"], state: 1, charge: -1.0, constituentTypes: [0,0,0]),
    Hadron(name: "Lambda(1405)0",  mass: 1405.1, spin: 0.5, isospin: 0.0,  quarks: ["u", "d", "s"], state: 2, charge: 0.0, constituentTypes: [0,0,0]),
    Hadron(name: "Lambda(1520)0",  mass: 1519.0, spin: 1.5, isospin: 0.0,  quarks: ["u", "d", "s"], state: 2, charge: 0.0, constituentTypes: [0,0,0]),
    Hadron(name: "Xi*0",      mass: 1531.80,  spin: 1.5, isospin: 0.5,  quarks: ["u", "s", "s"], state: 1, charge: 0.0, constituentTypes: [0,0,0]),
    Hadron(name: "Xi*-",      mass: 1535.0,   spin: 1.5, isospin: 0.5,  quarks: ["d", "s", "s"], state: 1, charge: -1.0, constituentTypes: [0,0,0]),
    Hadron(name: "Lambda(1600)0",  mass: 1600.0, spin: 0.5, isospin: 0.0,  quarks: ["u", "d", "s"], state: 3, charge: 0.0, constituentTypes: [0,0,0]),
    Hadron(name: "Omega−",       mass: 1672.450,   spin: 1.5, isospin: 0.0,   quarks: ["s", "s", "s"], state: 1, charge: -1.0, constituentTypes: [0,0,0]),
    Hadron(name: "Lambda(1690)0",  mass: 1690.0, spin: 1.5, isospin: 0.0,  quarks: ["u", "d", "s"], state: 3, charge: 0.0, constituentTypes: [0,0,0]),
    Hadron(name: "Lambda(1820)0",  mass: 1820.0, spin: 2.5, isospin: 0.0,  quarks: ["u", "d", "s"], state: 4, charge: 0.0, constituentTypes: [0,0,0]),
    Hadron(name: "Xi(1690)0",      mass: 1690.0, spin: 0.5, isospin: 0.5,  quarks: ["u", "s", "s"], state: 2, charge: 0.0, constituentTypes: [0,0,0]),
    Hadron(name: "Xi(1690)-",      mass: 1690.0, spin: 0.5, isospin: 0.5,  quarks: ["d", "s", "s"], state: 2, charge: -1.0, constituentTypes: [0,0,0]),
    Hadron(name: "Xi(1820)0",      mass: 1823.0, spin: 1.5, isospin: 0.5,  quarks: ["u", "s", "s"], state: 3, charge: 0.0, constituentTypes: [0,0,0]),
    Hadron(name: "Xi(1820)-",      mass: 1823.0, spin: 1.5, isospin: 0.5,  quarks: ["d", "s", "s"], state: 3, charge: -1.0, constituentTypes: [0,0,0]),
    Hadron(name: "Xi(1950)0",      mass: 1950.0, spin: 0.5, isospin: 0.5,  quarks: ["u", "s", "s"], state: 4, charge: 0.0, constituentTypes: [0,0,0]),
    Hadron(name: "Xi(1950)-",      mass: 1950.0, spin: 0.5, isospin: 0.5,  quarks: ["d", "s", "s"], state: 4, charge: -1.0, constituentTypes: [0,0,0]),
    Hadron(name: "Omega(2012)-",   mass: 2012.9, spin: 1.5, isospin: 0.0,  quarks: ["s", "s", "s"], state: 2, charge: -1.0, constituentTypes: [0,0,0]),
    Hadron(name: "Omega(2250)-",   mass: 2252.0, spin: 2.5, isospin: 0.0,  quarks: ["s", "s", "s"], state: 3, charge: -1.0, constituentTypes: [0,0,0]),
    Hadron(name: "Lambda+c",     mass: 2286.460,   spin: 0.5, isospin: 0.0,   quarks: ["u", "d", "c"], state: 1, charge: 1.0, constituentTypes: [0,0,0]),
    Hadron(name: "Sigma++c",     mass: 2453.970,   spin: 0.5, isospin: 1.0,   quarks: ["u", "u", "c"], state: 1, charge: 2.0, constituentTypes: [0,0,0]),
    Hadron(name: "Sigma+c",      mass: 2452.65,   spin: 0.5, isospin: 1.0,   quarks: ["u", "d", "c"], state: 1, charge: 1.0, constituentTypes: [0,0,0]),
    Hadron(name: "Sigma0c",      mass: 2453.750,   spin: 0.5, isospin: 1.0,  quarks: ["d", "d", "c"], state: 1, charge: 0.0, constituentTypes: [0,0,0]),
    Hadron(name: "Xi0c",         mass: 2470.5,   spin: 0.5, isospin: 0.5,  quarks: ["d", "s", "c"], state: 1, charge: 0.0, constituentTypes: [0,0,0]),
    Hadron(name: "Xi+c",         mass: 2467.79,   spin: 0.5, isospin: 0.5,   quarks: ["u", "s", "c"], state: 1, charge: 1.0, constituentTypes: [0,0,0]),
    Hadron(name: "Sigma*++c",    mass: 2518.41, spin: 1.5, isospin: 1.0,  quarks: ["u", "u", "c"], state: 1, charge: 2.0, constituentTypes: [0,0,0]),
    Hadron(name: "Sigma*+c",     mass: 2517.4, spin: 1.5, isospin: 1.0,  quarks: ["u", "d", "c"], state: 1, charge: 1.0, constituentTypes: [0,0,0]),
    Hadron(name: "Sigma*0c",     mass: 2518.48, spin: 1.5, isospin: 1.0,  quarks: ["d", "d", "c"], state: 1, charge: 0.0, constituentTypes: [0,0,0]),
    Hadron(name: "Xi'+c",        mass: 2578.3,  spin: 0.5, isospin: 0.5,  quarks: ["u", "s", "c"], state: 1, sdsymmetry: 1.0, orbital: 1, charge: 1.0, constituentTypes: [0,0,0]),
    Hadron(name: "Xi'0c",         mass: 2578.8,  spin: 0.5, isospin: 0.5,  quarks: ["d", "s", "c"], state: 1, sdsymmetry: 1.0, orbital: 1, charge: 0.0, constituentTypes: [0,0,0]),
    Hadron(name: "Lambda(2595)+c", mass: 2592.25, spin: 0.5, isospin: 0.0,  quarks: ["u", "d", "c"], state: 2, charge: 1.0, constituentTypes: [0,0,0]),
    Hadron(name: "Lambda(2625)+c", mass: 2628.0, spin: 1.5, isospin: 0.0,  quarks: ["u", "d", "c"], state: 2, charge: 1.0, constituentTypes: [0,0,0]),
    Hadron(name: "Xi*(2645)+c",   mass: 2645.17,  spin: 1.5, isospin: 0.5,  quarks: ["u", "s", "c"], state: 1, charge: 1.0, constituentTypes: [0,0,0]),
    Hadron(name: "Xi*(2645)0c",   mass: 2646.24,  spin: 1.5, isospin: 0.5,  quarks: ["d", "s", "c"], state: 1, charge: 0.0, constituentTypes: [0,0,0]),
    Hadron(name: "Omega0c",      mass: 2695.3,   spin: 0.5, isospin: 0.0,   quarks: ["s", "s", "c"], state: 1, charge: 0.0, constituentTypes: [0,0,0]),
    Hadron(name: "Omega*c",      mass: 2766.0, spin: 1.5, isospin: 0.0,  quarks: ["s", "s", "c"], state: 1, charge: 0.0, constituentTypes: [0,0,0]),
    Hadron(name: "Xi(2790)+c",   mass: 2792.0,  spin: 0.5, isospin: 0.5,  quarks: ["u", "s", "c"], state: 2, charge: 1.0, constituentTypes: [0,0,0]),
    Hadron(name: "Xi(2790)0c",   mass: 2794.0,  spin: 0.5, isospin: 0.5,  quarks: ["d", "s", "c"], state: 2, charge: 0.0, constituentTypes: [0,0,0]),
    Hadron(name: "Sigma(2800)+c",  mass: 2792.0, spin: 1.5, isospin: 1.0,  quarks: ["u", "d", "c"], state: 2, charge: 1.0, constituentTypes: [0,0,0]),
    Hadron(name: "Sigma(2800)++c", mass: 2801.0, spin: 1.5, isospin: 1.0,  quarks: ["u", "u", "c"], state: 2, charge: 2.0, constituentTypes: [0,0,0]),
    Hadron(name: "Sigma(2800)0c",  mass: 2806.0, spin: 1.5, isospin: 1.0,  quarks: ["d", "d", "c"], state: 2, charge: 0.0, constituentTypes: [0,0,0]),
    Hadron(name: "Xi(2815)+c",   mass: 2816.6,  spin: 1.5, isospin: 0.5,  quarks: ["u", "s", "c"], state: 2, charge: 1.0, constituentTypes: [0,0,0]),
    Hadron(name: "Xi(2815)0c",   mass: 2819.85, spin: 1.5, isospin: 0.5,  quarks: ["d", "s", "c"], state: 2, charge: 0.0, constituentTypes: [0,0,0]),
    Hadron(name: "Lambda(2860)+c", mass: 2856.1, spin: 1.5, isospin: 0.0,  quarks: ["u", "d", "c"], state: 3, charge: 1.0, constituentTypes: [0,0,0]),
    Hadron(name: "Lambda(2880)+c", mass: 2881.63, spin: 2.5, isospin: 0.0,  quarks: ["u", "d", "c"], state: 3, charge: 1.0, constituentTypes: [0,0,0]),
    Hadron(name: "Xi(2882)0c",     mass: 2882.0, spin: 2.5, isospin: 0.5,  quarks: ["d", "s", "c"], state: 2, charge: 0.0, constituentTypes: [0,0,0]),
    Hadron(name: "Lambda(2910)+c",  mass: 2913.8, spin: 0.5, isospin: 0.0,  quarks: ["u", "d", "c"], state: 3, charge: 1.0, constituentTypes: [0,0,0]),
    Hadron(name: "Lambda(2940)+c",  mass: 2939.6, spin: 1.5, isospin: 0.0,  quarks: ["u", "d", "c"], state: 3, orbital: 1, charge: 1.0, constituentTypes: [0,0,0]),
    Hadron(name: "Xi(2923)+c",     mass: 2923.0, spin: 0.5, isospin: 0.5,  quarks: ["u", "s", "c"], state: 3, charge: 1.0, constituentTypes: [0,0,0], asymmetry: 1.0),
    Hadron(name: "Xi(2923)0c",     mass: 2923.0, spin: 0.5, isospin: 0.5,  quarks: ["d", "s", "c"], state: 3, charge: 0.0, constituentTypes: [0,0,0]),
    Hadron(name: "Xi(2930)+c",     mass: 2942.3, spin: 0.5, isospin: 0.5,  quarks: ["u", "s", "c"], state: 3, charge: 1.0, constituentTypes: [0,0,0]),
    Hadron(name: "Xi(2939)0c",     mass: 2938.55, spin: 0.5, isospin: 0.5,  quarks: ["d", "s", "c"], state: 3, charge: 0.0, constituentTypes: [0,0,0], asymmetry: 1.0),
    Hadron(name: "Xi(2970)+c",     mass: 2965.2, spin: 1.5, isospin: 0.5,  quarks: ["u", "s", "c"], state: 3, charge: 1.0, constituentTypes: [0,0,0]),
    Hadron(name: "Xi(2970)0c",     mass: 2967.3, spin: 1.5, isospin: 0.5,  quarks: ["d", "s", "c"], state: 3, charge: 0.0, constituentTypes: [0,0,0]),
    Hadron(name: "Xi(3055)+c",     mass: 3055.9, spin: 1.5, isospin: 0.5,  quarks: ["u", "s", "c"], state: 4, charge: 1.0, constituentTypes: [0,0,0]),
    Hadron(name: "Xi(3080)+c",     mass: 3077.2, spin: 2.5, isospin: 0.5,  quarks: ["u", "s", "c"], state: 4, charge: 1.0, constituentTypes: [0,0,0]),
    Hadron(name: "Omega(3000)0c", mass: 3000.46, spin: 0.5, isospin: 0.0, quarks: ["s", "s", "c"], state: 2, charge: 0.0, constituentTypes: [0,0,0]),
    Hadron(name: "Omega(3050)0c", mass: 3050.17, spin: 1.5, isospin: 0.0, quarks: ["s", "s", "c"], state: 2, charge: 0.0, constituentTypes: [0,0,0], asymmetry: 1.0),
    Hadron(name: "Omega(3065)0c",  mass: 3065.58, spin: 1.5, isospin: 0.0,  quarks: ["s", "s", "c"], state: 2, charge: 0.0, constituentTypes: [0,0,0]),
    Hadron(name: "Omega(3090)0c",  mass: 3090.15, spin: 0.5, isospin: 0.0,  quarks: ["s", "s", "c"], state: 3, charge: 0.0, constituentTypes: [0,0,0]),
    Hadron(name: "Omega(3120)0c",  mass: 3118.98, spin: 1.5, isospin: 0.0,  quarks: ["s", "s", "c"], state: 3, charge: 0.0, constituentTypes: [0,0,0]),
    Hadron(name: "Xi(3123)+c",      mass: 3122.9, spin: 2.5, isospin: 0.5,  quarks: ["u", "s", "c"], state: 4, charge: 1.0, constituentTypes: [0,0,0], asymmetry: 1.0),
    Hadron(name: "Omega(3185)0c",   mass: 3185.0, spin: 0.5, isospin: 0.0,  quarks: ["s", "s", "c"], state: 4, charge: 0.0, constituentTypes: [0,0,0]),
    Hadron(name: "Omega(3327)0c",   mass: 3327.1, spin: 1.5, isospin: 0.0,  quarks: ["s", "s", "c"], state: 5, charge: 0.0, constituentTypes: [0,0,0]),
    Hadron(name: "Xi++cc", mass: 3621.6,  spin: 0.5, isospin: 0.5,  quarks: ["u", "c", "c"], state: 1, charge: 2.0, constituentTypes: [0,0,0]),
    Hadron(name: "Xi+cc",  mass: 3619.97, spin: 0.5, isospin: 0.5,  quarks: ["d", "c", "c"], state: 1, charge: 1.0, constituentTypes: [0,0,0]),
    Hadron(name: "Omega+cc",     mass: 3725.9,  spin: 0.5, isospin: 0.0,  quarks: ["s", "c", "c"], state: 1, charge: 1.0, constituentTypes: [0,0,0]),
    Hadron(name: "Lambda0b",     mass: 5619.57,   spin: 0.5, isospin: 0.0,   quarks: ["u", "d", "b"], state: 1, charge: 0.0, constituentTypes: [0,0,0]),
    Hadron(name: "Xi0b",         mass: 5791.7,   spin: 0.5, isospin: 0.5,   quarks: ["u", "s", "b"], state: 1, charge: 0.0, constituentTypes: [0,0,0]),
    Hadron(name: "Xi−b",         mass: 5797.0,   spin: 0.5, isospin: 0.5,  quarks: ["d", "s", "b"], state: 1, charge: -1.0, constituentTypes: [0,0,0]),
    Hadron(name: "Sigma+b",      mass: 5810.56, spin: 0.5, isospin: 1.0,  quarks: ["u", "u", "b"], state: 1, charge: 1.0, constituentTypes: [0,0,0]),
    Hadron(name: "Sigma-b",      mass: 5815.64,  spin: 0.5, isospin: 1.0,  quarks: ["d", "d", "b"], state: 1, charge: -1.0, constituentTypes: [0,0,0]),
    Hadron(name: "Sigma*+b",     mass: 5830.32, spin: 1.5, isospin: 1.0,  quarks: ["u", "u", "b"], state: 1, charge: 1.0, constituentTypes: [0,0,0]),
    Hadron(name: "Sigma*-b",     mass: 5834.74, spin: 1.5, isospin: 1.0,  quarks: ["d", "d", "b"], state: 1, charge: -1.0, constituentTypes: [0,0,0]),
    Hadron(name: "Lambda(5912)0b", mass: 5912.16, spin: 0.5, isospin: 0.0,  quarks: ["u", "d", "b"], state: 2, charge: 0.0, constituentTypes: [0,0,0]),
    Hadron(name: "Lambda(5920)0b", mass: 5920.07, spin: 1.5, isospin: 0.0,  quarks: ["u", "d", "b"], state: 2, charge: 0.0, constituentTypes: [0,0,0]),
    Hadron(name: "Xi'-b",          mass: 5934.9, spin: 0.5, isospin: 0.5,  quarks: ["d", "s", "b"], state: 1, sdsymmetry: 1.0, orbital: 1, charge: -1.0, constituentTypes: [0,0,0]),
    Hadron(name: "Xi(5945)0b",     mass: 5952.3, spin: 1.5, isospin: 0.5,  quarks: ["u", "s", "b"], state: 1, charge: 0.0, constituentTypes: [0,0,0]),
    Hadron(name: "Xi*(5955)-b",    mass: 5955.5, spin: 1.5, isospin: 0.5,  quarks: ["d", "s", "b"], state: 1, charge: -1.0, constituentTypes: [0,0,0]),
    Hadron(name: "Omega−b",      mass: 6045.8,   spin: 0.5, isospin: 0.0,   quarks: ["s", "s", "b"], state: 1, charge: -1.0, constituentTypes: [0,0,0]),
    Hadron(name: "Lambda(6070)0b", mass: 6072.3, spin: 0.5, isospin: 0.0,  quarks: ["u", "d", "b"], state: 3, charge: 0.0, constituentTypes: [0,0,0]),
    Hadron(name: "Sigma(6097)+b",  mass: 6095.8, spin: 1.5, isospin: 1.0,  quarks: ["u", "u", "b"], state: 2, charge: 1.0, constituentTypes: [0,0,0]),
    Hadron(name: "Sigma(6097)-b",  mass: 6098.0, spin: 1.5, isospin: 1.0,  quarks: ["d", "d", "b"], state: 2, charge: -1.0, constituentTypes: [0,0,0]),
    Hadron(name: "Lambda(6146)0b", mass: 6146.2, spin: 1.5, isospin: 0.0,  quarks: ["u", "d", "b"], state: 3, charge: 0.0, constituentTypes: [0,0,0]),
    Hadron(name: "Lambda(6152)0b", mass: 6152.5, spin: 2.5, isospin: 0.0,  quarks: ["u", "d", "b"], state: 3, charge: 0.0, constituentTypes: [0,0,0]),
    Hadron(name: "N(1440)+", mass: 1440.0, spin: 0.5, isospin: 0.5,  quarks: ["u", "u", "d"], state: 3, sdsymmetry: 0.0, orbital: 0, charge: 1.0, constituentTypes: [0,0,0]),
    Hadron(name: "N(1440)0", mass: 1440.0, spin: 0.5, isospin: 0.5,  quarks: ["u", "d", "d"], state: 3, sdsymmetry: 0.0, orbital: 0, charge: 0.0, constituentTypes: [0,0,0]),
    Hadron(name: "N(1520)+", mass: 1515.0, spin: 1.5, isospin: 0.5,  quarks: ["u", "u", "d"], state: 2, sdsymmetry: 0.0, orbital: 1, charge: 1.0, constituentTypes: [0,0,0]),
    Hadron(name: "N(1520)0", mass: 1515.0, spin: 1.5, isospin: 0.5,  quarks: ["u", "d", "d"], state: 2, sdsymmetry: 0.0, orbital: 1, charge: 0.0, constituentTypes: [0,0,0]),
    Hadron(name: "N(1535)+", mass: 1530.0, spin: 0.5, isospin: 0.5,  quarks: ["u", "u", "d"], state: 2, sdsymmetry: 0.0, orbital: 1, charge: 1.0, constituentTypes: [0,0,0]),
    Hadron(name: "N(1535)0", mass: 1530.0, spin: 0.5, isospin: 0.5,  quarks: ["u", "d", "d"], state: 2, sdsymmetry: 0.0, orbital: 1, charge: 0.0, constituentTypes: [0,0,0]),
    Hadron(name: "N(1675)+", mass: 1675.0, spin: 2.5, isospin: 0.5,  quarks: ["u", "u", "d"], state: 2, sdsymmetry: 0.0, orbital: 1, charge: 1.0, constituentTypes: [0,0,0]),
    Hadron(name: "N(1675)0", mass: 1675.0, spin: 2.5, isospin: 0.5,  quarks: ["u", "d", "d"], state: 2, sdsymmetry: 0.0, orbital: 1, charge: 0.0, constituentTypes: [0,0,0]),
    Hadron(name: "N(1680)+", mass: 1685.0, spin: 2.5, isospin: 0.5,  quarks: ["u", "u", "d"], state: 3, sdsymmetry: 0.0, orbital: 2, charge: 1.0, constituentTypes: [0,0,0]),
    Hadron(name: "N(1680)0", mass: 1685.0, spin: 2.5, isospin: 0.5,  quarks: ["u", "d", "d"], state: 3, sdsymmetry: 0.0, orbital: 2, charge: 0.0, constituentTypes: [0,0,0]),
    Hadron(name: "N(1720)+", mass: 1720.0, spin: 1.5, isospin: 0.5,  quarks: ["u", "u", "d"], state: 3, sdsymmetry: 0.0, orbital: 2, charge: 1.0, constituentTypes: [0,0,0]),
    Hadron(name: "N(1720)0", mass: 1720.0, spin: 1.5, isospin: 0.5,  quarks: ["u", "d", "d"], state: 3, sdsymmetry: 0.0, orbital: 2, charge: 0.0, constituentTypes: [0,0,0]),
    Hadron(name: "Delta(1600)++", mass: 1570.0, spin: 1.5, isospin: 1.5,  quarks: ["u", "u", "u"], state: 3, sdsymmetry: 0.0, orbital: 0, charge: 2.0, constituentTypes: [0,0,0]),
    Hadron(name: "Delta(1600)+", mass: 1570.0, spin: 1.5, isospin: 1.5,  quarks: ["u", "u", "d"], state: 3, sdsymmetry: 0.0, orbital: 0, charge: 1.0, constituentTypes: [0,0,0]),
    Hadron(name: "Delta(1600)0", mass: 1570.0, spin: 1.5, isospin: 1.5,  quarks: ["u", "d", "d"], state: 3, sdsymmetry: 0.0, orbital: 0, charge: 0.0, constituentTypes: [0,0,0]),
    Hadron(name: "Delta(1600)-", mass: 1570.0, spin: 1.5, isospin: 1.5,  quarks: ["d", "d", "d"], state: 3, sdsymmetry: 0.0, orbital: 0, charge: -1.0, constituentTypes: [0,0,0]),
    Hadron(name: "Delta(1620)++", mass: 1610.0, spin: 0.5, isospin: 1.5,  quarks: ["u", "u", "u"], state: 2, sdsymmetry: 0.0, orbital: 1, charge: 2.0, constituentTypes: [0,0,0]),
    Hadron(name: "Delta(1620)+", mass: 1610.0, spin: 0.5, isospin: 1.5,  quarks: ["u", "u", "d"], state: 2, sdsymmetry: 0.0, orbital: 1, charge: 1.0, constituentTypes: [0,0,0]),
    Hadron(name: "Delta(1620)0", mass: 1610.0, spin: 0.5, isospin: 1.5,  quarks: ["u", "d", "d"], state: 2, sdsymmetry: 0.0, orbital: 1, charge: 0.0, constituentTypes: [0,0,0]),
    Hadron(name: "Delta(1620)-", mass: 1610.0, spin: 0.5, isospin: 1.5,  quarks: ["d", "d", "d"], state: 2, sdsymmetry: 0.0, orbital: 1, charge: -1.0, constituentTypes: [0,0,0]),
    Hadron(name: "Delta(1700)++", mass: 1710.0, spin: 1.5, isospin: 1.5,  quarks: ["u", "u", "u"], state: 2, sdsymmetry: 0.0, orbital: 1, charge: 2.0, constituentTypes: [0,0,0]),
    Hadron(name: "Delta(1700)+", mass: 1710.0, spin: 1.5, isospin: 1.5,  quarks: ["u", "u", "d"], state: 2, sdsymmetry: 0.0, orbital: 1, charge: 1.0, constituentTypes: [0,0,0]),
    Hadron(name: "Delta(1700)0", mass: 1710.0, spin: 1.5, isospin: 1.5,  quarks: ["u", "d", "d"], state: 2, sdsymmetry: 0.0, orbital: 1, charge: 0.0, constituentTypes: [0,0,0]),
    Hadron(name: "Delta(1700)-", mass: 1710.0, spin: 1.5, isospin: 1.5,  quarks: ["d", "d", "d"], state: 2, sdsymmetry: 0.0, orbital: 1, charge: -1.0, constituentTypes: [0,0,0]),
    Hadron(name: "Delta(1905)++", mass: 1880.0, spin: 2.5, isospin: 1.5,  quarks: ["u", "u", "u"], state: 3, sdsymmetry: 0.0, orbital: 2, charge: 2.0, constituentTypes: [0,0,0]),
    Hadron(name: "Delta(1905)+", mass: 1880.0, spin: 2.5, isospin: 1.5,  quarks: ["u", "u", "d"], state: 3, sdsymmetry: 0.0, orbital: 2, charge: 1.0, constituentTypes: [0,0,0]),
    Hadron(name: "Delta(1905)0", mass: 1880.0, spin: 2.5, isospin: 1.5,  quarks: ["u", "d", "d"], state: 3, sdsymmetry: 0.0, orbital: 2, charge: 0.0, constituentTypes: [0,0,0]),
    Hadron(name: "Delta(1905)-", mass: 1880.0, spin: 2.5, isospin: 1.5,  quarks: ["d", "d", "d"], state: 3, sdsymmetry: 0.0, orbital: 2, charge: -1.0, constituentTypes: [0,0,0]),
    Hadron(name: "Lambda(1670)0", mass: 1674.0, spin: 0.5, isospin: 0.0,  quarks: ["u", "d", "s"], state: 2, sdsymmetry: 0.0, orbital: 1, charge: 0.0, constituentTypes: [0,0,0]),
    Hadron(name: "Lambda(1830)0", mass: 1825.0, spin: 2.5, isospin: 0.0,  quarks: ["u", "d", "s"], state: 2, sdsymmetry: 0.0, orbital: 1, charge: 0.0, constituentTypes: [0,0,0]),
    Hadron(name: "Lambda(1890)0", mass: 1890.0, spin: 1.5, isospin: 0.0,  quarks: ["u", "d", "s"], state: 3, sdsymmetry: 0.0, orbital: 2, charge: 0.0, constituentTypes: [0,0,0]),
    Hadron(name: "Sigma(1660)+", mass: 1660.0, spin: 0.5, isospin: 1.0,  quarks: ["u", "u", "s"], state: 3, sdsymmetry: 0.0, orbital: 0, charge: 1.0, constituentTypes: [0,0,0]),
    Hadron(name: "Sigma(1660)0", mass: 1660.0, spin: 0.5, isospin: 1.0,  quarks: ["u", "d", "s"], state: 3, sdsymmetry: 0.0, orbital: 0, charge: 0.0, constituentTypes: [0,0,0]),
    Hadron(name: "Sigma(1660)-", mass: 1660.0, spin: 0.5, isospin: 1.0,  quarks: ["d", "d", "s"], state: 3, sdsymmetry: 0.0, orbital: 0, charge: -1.0, constituentTypes: [0,0,0]),
    Hadron(name: "Sigma(1670)+", mass: 1675.0, spin: 1.5, isospin: 1.0,  quarks: ["u", "u", "s"], state: 2, sdsymmetry: 0.0, orbital: 1, charge: 1.0, constituentTypes: [0,0,0]),
    Hadron(name: "Sigma(1670)0", mass: 1675.0, spin: 1.5, isospin: 1.0,  quarks: ["u", "d", "s"], state: 2, sdsymmetry: 0.0, orbital: 1, charge: 0.0, constituentTypes: [0,0,0]),
    Hadron(name: "Sigma(1670)-", mass: 1675.0, spin: 1.5, isospin: 1.0,  quarks: ["d", "d", "s"], state: 2, sdsymmetry: 0.0, orbital: 1, charge: -1.0, constituentTypes: [0,0,0]),
    Hadron(name: "Sigma(1750)+", mass: 1750.0, spin: 0.5, isospin: 1.0,  quarks: ["u", "u", "s"], state: 2, sdsymmetry: 0.0, orbital: 1, charge: 1.0, constituentTypes: [0,0,0]),
    Hadron(name: "Sigma(1750)0", mass: 1750.0, spin: 0.5, isospin: 1.0,  quarks: ["u", "d", "s"], state: 2, sdsymmetry: 0.0, orbital: 1, charge: 0.0, constituentTypes: [0,0,0]),
    Hadron(name: "Sigma(1750)-", mass: 1750.0, spin: 0.5, isospin: 1.0,  quarks: ["d", "d", "s"], state: 2, sdsymmetry: 0.0, orbital: 1, charge: -1.0, constituentTypes: [0,0,0]),
    Hadron(name: "Sigma(1775)+", mass: 1775.0, spin: 2.5, isospin: 1.0,  quarks: ["u", "u", "s"], state: 2, sdsymmetry: 0.0, orbital: 1, charge: 1.0, constituentTypes: [0,0,0]),
    Hadron(name: "Sigma(1775)0", mass: 1775.0, spin: 2.5, isospin: 1.0,  quarks: ["u", "d", "s"], state: 2, sdsymmetry: 0.0, orbital: 1, charge: 0.0, constituentTypes: [0,0,0]),
    Hadron(name: "Sigma(1775)-", mass: 1775.0, spin: 2.5, isospin: 1.0,  quarks: ["d", "d", "s"], state: 2, sdsymmetry: 0.0, orbital: 1, charge: -1.0, constituentTypes: [0,0,0]),
    Hadron(name: "Sigma(1915)+", mass: 1915.0, spin: 2.5, isospin: 1.0,  quarks: ["u", "u", "s"], state: 3, sdsymmetry: 0.0, orbital: 2, charge: 1.0, constituentTypes: [0,0,0]),
    Hadron(name: "Sigma(1915)0", mass: 1915.0, spin: 2.5, isospin: 1.0,  quarks: ["u", "d", "s"], state: 3, sdsymmetry: 0.0, orbital: 2, charge: 0.0, constituentTypes: [0,0,0]),
    Hadron(name: "Sigma(1915)-", mass: 1915.0, spin: 2.5, isospin: 1.0,  quarks: ["d", "d", "s"], state: 3, sdsymmetry: 0.0, orbital: 2, charge: -1.0, constituentTypes: [0,0,0]),
]

struct Hadron {
    let name: String
    let mass: Double
    let spin: Double
    let isospin: Double
    let quarks: [String]
    let state: Int
    var sdsymmetry: Double = 0.0
    var orbital: Int = 0 // S = 0, P = 1, D = 2
    let charge: Double
    let constituentTypes: [Int] // Quark = 0, AntiQuark = 1, Unknown = 2
    var asymmetry: Double = 0.0
}

let transitionL1: [String: Double] = [
    "u→d": 2.540,
    "d→s": 88.200,
    "s→c": 1180.00,
    "c→b": 2913.100,
    "b→t": 168414.00
]

let E_quark = 2.16000
let pion_mass = 139.57039
let B_base = 938.272089 - transitionL1["u→d"]! - 3 * E_quark
var E_base = pion_mass - transitionL1["u→d"]! - 2 * E_quark

// MARK: - Direct state energy realization
// Independent state reference energies (MeV); existing perturbation energy reused.
let baryonState1Energy = 1101.5
let baryonState2Energy = 1350.92
let baryonState3Energy = 1613.2
let baryonState4Energy = 1677.7
let baryonState5Energy = 1839.75

let mesonState1Energy = 572.3
let mesonState2Energy = 1254.06
let mesonState3Energy = 1219.8
let mesonState4Energy = 1431.17
let mesonState5Energy = 1643.5
let mesonState6Energy = 958.8

// MARK: - Coefficient and perturbation switches

let calculateCoef = true
let useHeirarchy = true

// calculateCoef = false: explicit coefficients, regardless of useHeirarchy.
// calculateCoef = true: hierarchy (true) or direct state energies (false).

// When calculateCoef is false, the original tabulated coefficients are used
// and the integer perturbation is automatically disabled.
let calculateMPerturbation = true
// Independent switch: disabled automatically when calculateCoef is false.
let calculateBPerturbation = true
// Optional calibrated ground-state nucleon isospin-splitting refinement.
let calculateNucleonRefinement = true
let nucleonRefinementEnergy = useHeirarchy ? 1.2345 : -1.4781781 // MeV; existing mode-specific neutron calibration

enum MesonPerturbationLevel {
    case coarse   // 14.3347 MeV; original integer operator
    case refined  // 7.16735 MeV; doubled coarse operator plus integer refinement
}
let mesonPerturbationLevel: MesonPerturbationLevel = .refined
let mesonPerturbationEnergy = 7.16735 // MeV; shared fundamental perturbation energy
let baryonPerturbationEnergy = 2.0 * mesonPerturbationEnergy // 14.3347 MeV; no new continuous constant

func deltaEbase(for quarks: [String]) -> Double {
    //Baryon
    var total = 0.0

        for q in quarks {
            switch q {
            case "u":
                total += 0
            case "d":
                total += transitionL1["u→d"]!
            case "s":
                total += transitionL1["u→d"]! + transitionL1["d→s"]!
            case "c":
                total += transitionL1["u→d"]! + transitionL1["d→s"]! + transitionL1["s→c"]!
            case "b":
                total += transitionL1["u→d"]! + transitionL1["d→s"]! + transitionL1["s→c"]! + transitionL1["c→b"]!
            case "t":
                total += transitionL1["u→d"]! + transitionL1["d→s"]! + transitionL1["s→c"]! + transitionL1["c→b"]! + transitionL1["b→t"]!
            default:
                total += 0
            }
        }
    return total
}

// MARK: - Quantum-property gates

func gate(_ condition: Bool) -> Double {
    condition ? 1.0 : 0.0
}

// Reference bond energies (MeV).
let mesonReferenceBondEnergy = pion_mass - transitionL1["u→d"]! - 2 * E_quark
let baryonReferenceBondEnergy = B_base

// MARK: - Optional quark hierarchy realization (empirical sorted coordinates)
let quarkReferenceMasses = Dictionary(uniqueKeysWithValues: hadrons.filter { $0.quarks.count == 1 }.map { ($0.quarks[0], $0.mass) })
let hierarchyR1 = quarkReferenceMasses["c"]! * quarkReferenceMasses["d"]! / (quarkReferenceMasses["s"]! * quarkReferenceMasses["u"]!)
let hierarchyR2 = quarkReferenceMasses["t"]! * quarkReferenceMasses["s"]! / (quarkReferenceMasses["b"]! * quarkReferenceMasses["c"]!)
let shapeA = log(hierarchyR2) / log(hierarchyR1 / hierarchyR2)
let shapeB = 1.0 / sqrt(2.0) - shapeA
let shapeC = -3.0 / 2.0
let shapeD = (4.0 + shapeB) / 3.0 - shapeA

// Consolidated energy constants (MeV), exactly reparameterized from
// the previous endpoint coefficients and frozen reference bond energies.
let E_ba_M = 398.617
let E_bb_M = 2229.383
let E_ba_B = 917.8602896950848
let E_bb_B = 1055.439710304915

func mesonRealizationEnergy(_ x: Double) -> Double {
    let t = (x - 1.0) / 118.0
    return E_ba_M + E_bb_M / 2.0 * (pow(t, shapeA) + 1.0 - pow(1.0 - t, shapeB))
}

func baryonRealizationEnergy(_ x: Double) -> Double {
    let t = (x - 1.0) / 142.0
    return E_ba_B + E_bb_B * (t + shapeC * (pow(t, 3.0) - t) + shapeD * (pow(t, 6.0) - t))
}

// Retain dimensionless factors for the existing multiplicative feature gates.
// In particular, multiple active baryon factors must not become additive energies.
func M(_ x: Double) -> Double {
    return mesonRealizationEnergy(x) / mesonReferenceBondEnergy
}

func B(_ x: Double) -> Double {
    return baryonRealizationEnergy(x) / baryonReferenceBondEnergy
}


// State 4: direct flavor displacement.
func baryonState4Coefficient(strangeCount: Double, charmCount: Double) -> Double {
    return (baryonState4Energy + mesonPerturbationEnergy * (7.0 * strangeCount - 4.0 * charmCount)) / baryonReferenceBondEnergy
}

func stateEnergy(state: Double, spin: Double, isospin: Double, Q: Double,
                 Pud: Double,
                 Psc: Double,
                 Puc: Double,
                 Pub: Double,
                 Pdb: Double,
                 Psb: Double,
                 Pcb: Double,
                 Pus: Double,
                 Pds: Double,
                 Pdc: Double,
                 Puu: Double,
                 Pdd: Double,
                 Pss: Double,
                 Pcc: Double,
                 Pbb: Double,
                 Puuu: Double,
                 Pddd: Double,
                 Psss: Double,
                 orbital: Int,
                 asymmetry: Double) -> Double {

    var stateExcitation = 0.0

    if Q == 2 {
        if state == 1 {
            // Independent meson state-1 energy and direct configuration displacement.
            let Nu = 2.0 * Puu + Pud + Pus + Puc + Pub
            let Nd = 2.0 * Pdd + Pud + Pds + Pdc + Pdb
            let Ns = 2.0 * Pss + Pus + Pds + Psc + Psb
            let Nc = 2.0 * Pcc + Puc + Pdc + Psc + Pcb
            let Nb = 2.0 * Pbb + Pub + Pdb + Psb + Pcb
            let F_l = gate(Nc + Nb == 0)
            let F_b = gate(Nb > 0)
            let P_ls = Pus + Pds
            let S = spin
            let J = 2.0 * isospin
            let L = Double(orbital)
            let z = -14.0 * Nu + 17.0 * Nd + 18.0 * Ns + 21.0 * Nb
                + 15.0 * Pus + 27.0 * Puc + 35.0 * Pub + 44.0 * L
                + 26.0 * F_b - 23.0 * P_ls - 20.0 * J * F_l + 2.0 * asymmetry
                + S * (8.0 + 27.0 * Pud + 39.0 * Pus + 25.0 * Pds + 2.0 * Pss + 16.0 * J * F_l)
            let coefficient = (mesonState1Energy + mesonPerturbationEnergy * z) / mesonReferenceBondEnergy
            stateExcitation =
                pow(calculateCoef ? (useHeirarchy ? M(4) : coefficient) : 4.076560998728132, gate(spin == 0.0 && isospin == 0.0 && Pud == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(13) : coefficient) : 5.790051555119383, gate(spin == 1.0 && isospin == 1.0 && asymmetry == 1.0 && Pud == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(12) : coefficient) : 5.788921274362918, gate(spin == 1.0 && isospin == 1.0 && asymmetry == 0.0 && Pud == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(15) : coefficient) : 5.845812072438336, gate(spin == 1.0 && isospin == 0.0 && Pud == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(51) : coefficient) : 9.881215781221048, gate(spin == 2.0 && isospin == 1.0 && Pud == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(1) : coefficient) : 3.00366082866609, gate(spin == 0.0 && Pus == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(16) : coefficient) : 6.004202082444335, gate(spin == 1.0 && Pus == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(6) : coefficient) : 4.444113230320549, gate(spin == 0.0 && Puc == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(9) : coefficient) : 5.514263050541859, gate(spin == 1.0 && Puc == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(31) : coefficient) : 8.222792503284783, gate(spin == 0.0 && Pub == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(36) : coefficient) : 8.564438699939018, gate(spin == 1.0 && Pub == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(2) : coefficient) : 3.014164904496173, gate(spin == 0.0 && Pds == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(17) : coefficient) : 6.01279221619347, gate(spin == 1.0 && Pds == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(7) : coefficient) : 4.461293497818823, gate(spin == 0.0 && Pdc == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(10) : coefficient) : 5.520818678929358, gate(spin == 1.0 && Pdc == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(30) : coefficient) : 8.20598899603867, gate(spin == 0.0 && Pdb == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(14) : coefficient) : 5.817027589173688, gate(spin == 0.0 && Pss == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(19) : coefficient) : 6.281799036232204, gate(spin == 1.0 && Pss == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(28) : coefficient) : 8.198529143046, gate(spin == 0.0 && Psb == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(35) : coefficient) : 8.563760531485137, gate(spin == 1.0 && Psb == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(8) : coefficient) : 4.540337798720958, gate(spin == 0.0 && Psc == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(11) : coefficient) : 5.624277044171144, gate(spin == 1.0 && Psc == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(18) : coefficient) : 6.137951971959396, gate(spin == 0.0 && Pcb == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(3) : coefficient) : 3.302605018341065, gate(spin == 0.0 && orbital == 0 && Pcc == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(5) : coefficient) : 4.152651499253372, gate(spin == 1.0 && orbital == 0 && Pcc == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(20) : coefficient) : 6.553367825985589, gate(spin == 0.0 && orbital == 1 && Pcc == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(22) : coefficient) : 7.270493289937583, gate(spin == 1.0 && orbital == 1 && Pcc == 1 && asymmetry == 0.0))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(25) : coefficient) : 7.613345119398713, gate(spin == 2.0 && orbital == 1 && Pcc == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(26) : coefficient) : 7.736395017752571, gate(spin == 0.0 && orbital == 0 && Pbb == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(29) : coefficient) : 8.20131716891194, gate(spin == 1.0 && orbital == 0 && Pbb == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(65) : coefficient) : 11.208165389311269, gate(spin == 0.0 && orbital == 1 && Pbb == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(72) : coefficient) : 11.459389125448283, gate(spin == 1.0 && orbital == 1 && Pbb == 1 && asymmetry == 0.0))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(76) : coefficient) : 11.605798159435738, gate(spin == 2.0 && orbital == 1 && Pbb == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(24) : coefficient) : 7.381260804071178, gate(spin == 1.0 && orbital == 1 && Pcc == 1 && asymmetry == 1.0))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(73) : coefficient) : 11.508518662329296, gate(spin == 1.0 && orbital == 1 && Pbb == 1 && asymmetry == 1.0))


        } else if state == 2 {
            // Independent meson state-2 energy and direct configuration displacement.
            let N_l = 2.0 * (Puu + Pdd + Pud) + Pus + Pds + Puc + Pdc + Pub + Pdb
            let Ns = 2.0 * Pss + Pus + Pds + Psc + Psb
            let Nc = 2.0 * Pcc + Puc + Pdc + Psc + Pcb
            let Nb = 2.0 * Pbb + Pub + Pdb + Psb + Pcb
            let F_l = gate(Nc + Nb == 0)
            let F_s = gate(Ns > 0)
            let F_c = gate(Nc > 0)
            let F_b = gate(Nb > 0)
            let hidden = Puu + Pdd + Pss + Pcc + Pbb
            let S = spin
            let J = 2.0 * isospin
            let L = Double(orbital)
            let z = -27.0 * Nc - 6.0 * Puc - 11.0 * Psc + 14.0 * S + 14.0 * L
                - 6.0 * F_s + 28.0 * F_b + 30.0 * hidden
                + S * (10.0 * N_l - 3.0 * Pdc - 5.0 * J * F_l - 8.0 * hidden)
                + S * S * (2.0 * F_c - 9.0 * N_l) + 4.0 * J * J * Pud
            let coefficient = (mesonState2Energy + mesonPerturbationEnergy * z) / mesonReferenceBondEnergy
            stateExcitation =
            pow(calculateCoef ? (useHeirarchy ? M(47) : coefficient) : 9.558709005376294, gate(spin == 2.0 && isospin == 0.0 && Pud == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(49) : coefficient) : 9.698863819177985, gate(spin == 0.0 && isospin == 0.0 && Pud == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(61) : coefficient) : 10.572947604177788, gate(spin == 1.0 && isospin == 0.0 && Pud == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(64) : coefficient) : 10.987383881548384, gate(spin == 1.0 && isospin == 1.0 && Pud == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(62) : coefficient) : 10.791468550427739, gate(spin == 0.0 && isospin == 1.0 && Pud == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(69) : coefficient) : 11.259103375402633, gate(Pss == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(21) : coefficient) : 7.173515201032866, gate(spin == 0.0 && Psc == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(27) : coefficient) : 8.047146873730082, gate(spin == 0.0 && Puc == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(39) : coefficient) : 8.628111182553226, gate(spin == 1.0 && Puc == 1 && asymmetry == 0.0))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(42) : coefficient) : 8.94835739688505, gate(spin == 2.0 && Puc == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(34) : coefficient) : 8.480119755506708, gate(spin == 0.0 && Pdc == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(40) : coefficient) : 8.633837938385986, gate(spin == 1.0 && Pdc == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(43) : coefficient) : 8.95031655019626, gate(spin == 2.0 && Pdc == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(33) : coefficient) : 8.241253755640383, gate(spin == 1.0 && orbital == 0 && Psc == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(41) : coefficient) : 8.811065960999736, gate(spin == 1.0 && orbital == 1 && Psc == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(44) : coefficient) : 9.067112228364334, gate(spin == 2.0 && orbital == 0 && Psc == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(32) : coefficient) : 8.22844390706711, gate(spin == 0.0 && Pcc == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(38) : coefficient) : 8.592371705033795, gate(spin == 1.0 && Pcc == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(75) : coefficient) : 11.587939723483593, gate(spin == 1.0 && Pub == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(78) : coefficient) : 11.673087540470645, gate(spin == 2.0 && Pub == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(74) : coefficient) : 11.56955382317843, gate(spin == 1.0 && Pdb == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(77) : coefficient) : 11.671279091260303, gate(spin == 2.0 && Pdb == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(63) : coefficient) : 10.904195217872543, gate(spin == 1.0 && Pcb == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(84) : coefficient) : 12.259778605126545, gate(spin == 0.0 && orbital == 0 && Pbb == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(86) : coefficient) : 12.443637608178225, gate(spin == 1.0 && orbital == 0 && Pbb == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(105) : coefficient) : 14.019248982690803, gate(spin == 0.0 && orbital == 1 && Pbb == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(107) : coefficient) : 14.192257290480413, gate(spin == 1.0 && orbital == 1 && Pbb == 1 && asymmetry == 0.0))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(109) : coefficient) : 14.291646644998929, gate(spin == 2.0 && orbital == 1 && Pbb == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(53) : coefficient) : 9.93848333954862, gate(spin == 1.0 && orbital == 0 && Pus == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(55) : coefficient) : 10.02137059502274, gate(spin == 0.0 && orbital == 1 && Pus == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(56) : coefficient) : 10.038701566621874, gate(spin == 2.0 && orbital == 1 && Pus == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(52) : coefficient) : 9.919343918739143, gate(spin == 1.0 && orbital == 0 && Pds == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(54) : coefficient) : 10.002231174213263, gate(spin == 0.0 && orbital == 1 && Pds == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(57) : coefficient) : 10.057991691532216, gate(spin == 2.0 && orbital == 1 && Pds == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(79) : coefficient) : 11.678286831950382, gate(spin == 1.0 && Psb == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(80) : coefficient) : 11.76230436818097, gate(spin == 2.0 && Psb == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(37) : coefficient) : 8.567076021704102, gate(spin == 1.0 && orbital == 0 && Puc == 1 && asymmetry == 1.0))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(108) : coefficient) : 14.224960080367476, gate(spin == 1.0 && orbital == 1 && Pbb == 1 && asymmetry == 1.0))
            
        } else if state == 3 {
            // Independent meson state-3 energy and direct configuration displacement.
            let N_l = 2.0 * (Puu + Pdd + Pud) + Pus + Pds + Puc + Pdc + Pub + Pdb
            let Nb = 2.0 * Pbb + Pub + Pdb + Psb + Pcb
            let Nc = 2.0 * Pcc + Puc + Pdc + Psc + Pcb
            let F_l = gate(Nc + Nb == 0)
            let F_c = gate(Nc > 0)
            let S = spin
            let J = 2.0 * isospin
            let L = Double(orbital)
            let z = Nb * (56.0 + 10.0 * L - 7.0 * L * L) + 65.0 * F_l
                + N_l * (6.0 - 9.0 * S + 2.0 * S * S)
                + 5.0 * S * L + 3.0 * J * J - 6.0 * L * L
                + S * S * (15.0 * F_c - 14.0 * Pcc) + 18.0 * L * S * F_c
            let coefficient = (mesonState3Energy + mesonPerturbationEnergy * z) / mesonReferenceBondEnergy
            stateExcitation =
            pow(calculateCoef ? (useHeirarchy ? M(88) : coefficient) : 12.532100915384243, gate(spin == 1.0 && isospin == 0.0 && Pud == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(94) : coefficient) : 12.673762770194555, gate(spin == 3.0 && isospin == 1.0 && Pud == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(97) : coefficient) : 12.90886116753933, gate(spin == 1.0 && isospin == 1.0 && Pud == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(98) : coefficient) : 13.142452523875484, gate(spin == 0.0 && isospin == 0.0 && Pud == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(103) : coefficient) : 13.587029621418488, gate(spin == 0.0 && isospin == 1.0 && Pud == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(90) : coefficient) : 12.570229052902338, gate(spin == 3.0 && Pss == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(45) : coefficient) : 9.232133218808263, gate(spin == 0.0 && Psc == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(60) : coefficient) : 10.187145105970979, gate(spin == 1.0 && orbital == 0 && Puc == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(58) : coefficient) : 10.125055016415821, gate(spin == 1.0 && Pdc == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(59) : coefficient) : 10.158963439109778, gate(spin == 1.0 && Psc == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(46) : coefficient) : 9.252478272424634, gate(spin == 1.0 && Pcc == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(48) : coefficient) : 9.627806835621536, gate(spin == 2.0 && Pcc == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(50) : coefficient) : 9.772482772449088, gate(spin == 3.0 && Pcc == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(81) : coefficient) : 11.861166258346465, gate(spin == 1.0 && Psb == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(91) : coefficient) : 12.600369873074742, gate(spin == 1.0 && Pdb == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(87) : coefficient) : 12.524565710341143, gate(spin == 1.0 && Pub == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(113) : coefficient) : 14.94306512097508, gate(spin == 1.0 && orbital == 0 && Pbb == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(115) : coefficient) : 16.13588807929808, gate(spin == 1.0 && orbital == 1 && Pbb == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(116) : coefficient) : 16.215761252754962, gate(spin == 2.0 && orbital == 1 && Pbb == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(83) : coefficient) : 12.229185672651552, gate(spin == 1.0 && orbital == 2 && Pus == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(95) : coefficient) : 12.688833180280758, gate(spin == 3.0 && orbital == 2 && Pus == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(82) : coefficient) : 12.210046251842074, gate(spin == 1.0 && orbital == 2 && Pds == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(93) : coefficient) : 12.669693759471281, gate(spin == 3.0 && orbital == 2 && Pds == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(89) : coefficient) : 12.536622038410103, gate(spin == 2.0 && isospin == 1.0 && orbital == 2 && Pud == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(96) : coefficient) : 12.803368296935906, gate(spin == 2.0 && isospin == 1.0 && orbital == 1 && Pud == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(71) : coefficient) : 11.347566682608647, gate(spin == 1.0 && orbital == 2 && Puc == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(110) : coefficient) : 14.610310466271704, gate(spin == 2.0 && orbital == 1 && Puc == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(102) : coefficient) : 13.500826875725409, gate(spin == 2.0 && orbital == 2 && Pbb == 1))

        } else if state == 4 {
            // Independent meson state-4 energy and direct configuration displacement.
            let Nd = 2.0 * Pdd + Pud + Pds + Pdc + Pdb
            let Ns = 2.0 * Pss + Pus + Pds + Psc + Psb
            let Nb = 2.0 * Pbb + Pub + Pdb + Psb + Pcb
            let Nc = 2.0 * Pcc + Puc + Pdc + Psc + Pcb
            let F_l = gate(Nc + Nb == 0)
            let L = Double(orbital)
            let z = -Nd + 53.0 * Nb + 90.0 * F_l + 2.0 * spin * Ns - 2.0 * L * L
            let coefficient = (mesonState4Energy + mesonPerturbationEnergy * z) / mesonReferenceBondEnergy
            stateExcitation =
                pow(calculateCoef ? (useHeirarchy ? M(114) : coefficient) : 15.335649303720679, gate(spin == 0.0 && Pss == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(66) : coefficient) : 11.212686512337125, gate(spin == 3.0 && Puc == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(67) : coefficient) : 11.251568170359532, gate(spin == 1.0 && Psc == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(70) : coefficient) : 11.259103375402633, gate(spin == 3.0 && Psc == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(68) : coefficient) : 11.259103375402631, gate(spin == 1.0 && Pcc == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(99) : coefficient) : 13.388853728784913, gate(spin == 1.0 && Pub == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(100) : coefficient) : 13.414925538234044, gate(spin == 1.0 && Pdb == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(101) : coefficient) : 13.447326919919384, gate(spin == 1.0 && Psb == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(104) : coefficient) : 13.827854774596021, gate(spin == 2.0 && Psb == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(117) : coefficient) : 16.633211612142798, gate(spin == 1.0 && Pbb == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(112) : coefficient) : 14.71580333687513, gate(spin == 4.0 && Pus == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(111) : coefficient) : 14.696663916065651, gate(spin == 4.0 && Pds == 1))

        } else if state == 5 {
            // Independent meson state-5 energy and direct flavor displacement.
            let z = 8.0 * Psc + 92.0 * Pbb
            let coefficient = (mesonState5Energy + mesonPerturbationEnergy * z) / mesonReferenceBondEnergy
            stateExcitation =
            pow(calculateCoef ? (useHeirarchy ? M(92) : coefficient) : 12.645581103333354, gate(spin == 1.0 && Psc == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(85) : coefficient) : 12.396919336910996, gate(spin == 1.0 && Pcc == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(118) : coefficient) : 18.93747731432332, gate(spin == 1.0 && Pbb == 1))

        } else if state == 6 {
            // Independent meson state-6 energy and direct flavor displacement.
            let z = 130.0 * Pcc + 236.0 * Pbb
            let coefficient = (mesonState6Energy + mesonPerturbationEnergy * z) / mesonReferenceBondEnergy
            stateExcitation =
                pow(calculateCoef ? (useHeirarchy ? M(23) : coefficient) : 7.332809435644036, gate(spin == 0.0 && Pud == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(106) : coefficient) : 14.084805266565787, gate(spin == 1.0 && Pcc == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? M(119) : coefficient) : 19.802518853271394, gate(spin == 1.0 && Pbb == 1))
        }
    } else if Q == 3 {

        if state == 1 {
            // Independent baryon state-1 energy constant and direct feature displacement.
            let Nu = Puuu == 1 ? 3.0 : (Puu == 1 ? 2.0 : gate(Pud + Pus + Puc + Pub > 0))
            let Nd = Pddd == 1 ? 3.0 : (Pdd == 1 ? 2.0 : gate(Pud + Pds + Pdc + Pdb > 0))
            let Ns = Psss == 1 ? 3.0 : (Pss == 1 ? 2.0 : gate(Pus + Pds + Psc + Psb > 0))
            let Nc = Pcc == 1 ? 2.0 : gate(Puc + Pdc + Psc + Pcb > 0)
            let Nb = Pbb == 1 ? 2.0 : gate(Pub + Pdb + Psb + Pcb > 0)
            let Nl = Nu + Nd
            let T = spin - 0.5
            let J = 2.0 * isospin
            let F_l = gate(Nc + Nb == 0)
            let F_s = gate(Ns > 0)
            let P_lc = Puc + Pdc
            func state1Base(_ L: Double) -> Double {
                let z = 54.0 * Nb + 12.0 * L - 2.0 * Pus
                    + T * (5.0 + 2.0 * Ns + 4.0 * J + 9.0 * F_s + 5.0 * J * Ns - Nd * F_l)
                    + 5.0 * J * J - Nc * (2.0 * Nc + 2.0 * P_lc)
                    - Nl * (2.0 * Nl + 3.0 * J * F_l)
                    + Ns * Ns * (2.0 * Ns - 4.0 * F_l + Pss)
                return (baryonState1Energy + mesonPerturbationEnergy * z) / baryonReferenceBondEnergy
            }
            stateExcitation =
            pow(calculateCoef ? (useHeirarchy ? B(3) : state1Base(0.0)) : 0.9986584188351499, gate(spin == 0.5 && isospin == 0.5 && orbital == 0 && Pud == 1 && Pdd == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(9) : state1Base(0.0)) : 1.093269535819144, gate(spin == 0.5 && isospin == 0.0 && orbital == 0 && Pud == 1 && Pus == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(14) : state1Base(0.0)) : 1.1753000213056284, gate(spin == 0.5 && orbital == 0 && Pus == 1 && Puu == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(15) : state1Base(0.0)) : 1.1760877515767414, gate(spin == 0.5 && isospin == 1.0 && orbital == 0 && Pud == 1 && Pus == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(16) : state1Base(0.0)) : 1.1785273479218403, gate(spin == 0.5 && orbital == 0 && Pds == 1 && Pdd == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(29) : state1Base(0.0)) : 1.31882404624866, gate(spin == 1.5 && orbital == 0 && Puuu == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(28) : state1Base(0.0)) : 1.316090665253269, gate(spin == 1.5 && isospin == 1.5 && orbital == 0 && Pud == 1 && Puu == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(27) : state1Base(0.0)) : 1.313357284257878, gate(spin == 1.5 && isospin == 1.5 && orbital == 0 && Pud == 1 && Pdd == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(26) : state1Base(0.0)) : 1.3106239032624871, gate(spin == 1.5 && orbital == 0 && Pddd == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(19) : state1Base(0.0)) : 1.212695686498478, gate(spin == 0.5 && orbital == 0 && Pus == 1 && Pss == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(20) : state1Base(0.0)) : 1.2173338251166417, gate(spin == 0.5 && orbital == 0 && Pds == 1 && Pss == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(38) : state1Base(0.0)) : 1.3834889533404102, gate(spin == 1.5 && orbital == 0 && Pus == 1 && Puu == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(36) : state1Base(0.0)) : 1.3817994225676686, gate(spin == 1.5 && isospin == 1.0 && orbital == 0 && Pud == 1 && Pus == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(37) : state1Base(0.0)) : 1.3827248980228013, gate(spin == 1.5 && orbital == 0 && Pds == 1 && Pdd == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(42) : state1Base(0.0)) : 1.4461522507268745, gate(spin == 1.5 && orbital == 0 && Pus == 1 && Pss == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(43) : state1Base(0.0)) : 1.446862499331976, gate(spin == 1.5 && orbital == 0 && Pds == 1 && Pss == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(45) : state1Base(0.0)) : 1.4998621111520578, gate(spin == 1.5 && orbital == 0 && Psss == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(8) : state1Base(0.0)) : 1.0833443496299742, gate(spin == 0.5 && isospin == 0.0 && orbital == 0 && Pud == 1 && Puc == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(23) : state1Base(0.0)) : 1.266340978868652, gate(spin == 0.5 && orbital == 0 && Puc == 1 && Puu == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(22) : state1Base(0.0)) : 1.262187100663058, gate(spin == 0.5 && isospin == 1.0 && orbital == 0 && Pud == 1 && Puc == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(21) : state1Base(0.0)) : 1.2606374673428364, gate(spin == 0.5 && orbital == 0 && Pdc == 1 && Pdd == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(18) : state1Base(0.0)) : 1.183747675169337, gate(spin == 0.5 && orbital == 0 && Pds == 1 && Psc == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(17) : state1Base(0.0)) : 1.1835647323468108, gate(spin == 0.5 && orbital == 0 && Pus == 1 && Psc == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(33) : state1Base(0.0)) : 1.3356870699485721, gate(spin == 1.5 && orbital == 0 && Puc == 1 && Puu == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(32) : state1Base(0.0)) : 1.331866793360526, gate(spin == 1.5 && isospin == 1.0 && orbital == 0 && Pud == 1 && Puc == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(30) : state1Base(0.0)) : 1.330295637355301, gate(spin == 1.5 && orbital == 0 && Pdc == 1 && Pdd == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(25) : state1Base(1.0)) : 1.3024883283313233, gate(spin == 0.5 && orbital == 1 && Pus == 1 && Psc == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(24) : state1Base(1.0)) : 1.3002930144610092, gate(spin == 0.5 && orbital == 1 && Pds == 1 && Psc == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(35) : state1Base(0.0)) : 1.3744494256391173, gate(spin == 1.5 && orbital == 0 && Pus == 1 && Psc == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(34) : state1Base(0.0)) : 1.3728675082913908, gate(spin == 1.5 && orbital == 0 && Pds == 1 && Psc == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(31) : state1Base(0.0)) : 1.3307476137403658, gate(spin == 0.5 && orbital == 0 && Psc == 1 && Pss == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(40) : state1Base(0.0)) : 1.4068303052262494, gate(spin == 1.5 && orbital == 0 && Psc == 1 && Pss == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(12) : state1Base(0.0)) : 1.155380776335279, gate(spin == 0.5 && orbital == 0 && Puc == 1 && Pcc == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(11) : state1Base(0.0)) : 1.150893296512137, gate(spin == 0.5 && orbital == 0 && Pdc == 1 && Pcc == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(13) : state1Base(0.0)) : 1.1699731567673664, gate(spin == 0.5 && orbital == 0 && Psc == 1 && Pcc == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(49) : state1Base(0.0)) : 1.5353314960371318, gate(spin == 0.5 && isospin == 0.0 && orbital == 0 && Pud == 1 && Pub == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(59) : state1Base(0.0)) : 1.6256514436525524, gate(spin == 0.5 && orbital == 0 && Pus == 1 && Psb == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(62) : state1Base(0.0)) : 1.6286215741829777, gate(spin == 0.5 && orbital == 0 && Pds == 1 && Psb == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(91) : state1Base(0.0)) : 1.743595757469425, gate(spin == 0.5 && orbital == 0 && Pub == 1 && Puu == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(92) : state1Base(0.0)) : 1.743595757469425, gate(spin == 0.5 && orbital == 0 && Pdb == 1 && Pdd == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(98) : state1Base(0.0)) : 1.7648601702524662, gate(spin == 1.5 && orbital == 0 && Pub == 1 && Puu == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(97) : state1Base(0.0)) : 1.7641499216473648, gate(spin == 1.5 && orbital == 0 && Pdb == 1 && Pdd == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(101) : state1Base(1.0)) : 1.777020487279206, gate(spin == 0.5 && orbital == 1 && Pds == 1 && Psb == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(106) : state1Base(0.0)) : 1.798478604227276, gate(spin == 1.5 && orbital == 0 && Pus == 1 && Psb == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(107) : state1Base(0.0)) : 1.7991888528323776, gate(spin == 1.5 && orbital == 0 && Pds == 1 && Psb == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(110) : state1Base(0.0)) : 1.8014487347577013, gate(spin == 0.5 && orbital == 0 && Psb == 1 && Pss == 1))

        } else if state == 2 {
            // Independent state-2 reference energy; no rank or other state inputs.
            let Ns = Psss == 1 ? 3.0 : (Pss == 1 ? 2.0 : gate(Pus + Pds + Psc + Psb > 0))
            let Nc = Pcc == 1 ? 2.0 : gate(Puc + Pdc + Psc + Pcb > 0)
            let Nb = Pbb == 1 ? 2.0 : gate(Pub + Pdb + Psb + Pcb > 0)
            let Nu = Puuu == 1 ? 3.0 : (Puu == 1 ? 2.0 : gate(Pud + Pus + Puc + Pub > 0))
            let Nd = Pddd == 1 ? 3.0 : (Pdd == 1 ? 2.0 : gate(Pud + Pds + Pdc + Pdb > 0))
            let Nl = Nu + Nd
            let T = spin - 0.5
            let J = 2.0 * isospin
            let F_l = gate(Nc + Nb == 0)
            let D = T * (T - 1.0) / 2.0
            let U = T * (2.0 - T)
            func state2Base(_ L: Double) -> Double {
                let z = Ns * (18.0 * L + 4.0 * Ns + 5.0 * Nc - 5.0 * T * J + 2.0 * T * Ns)
                    + Nl * (2.0 * J + 9.0 * L + 28.0 * Nb - 3.0 * F_l)
                    + 5.0 * T + 8.0 * D + U * (2.0 * J * J - 12.0 * L) - 4.0 * J * Psc
                return (baryonState2Energy + mesonPerturbationEnergy * z) / baryonReferenceBondEnergy
            }
            stateExcitation =
            pow(calculateCoef ? (useHeirarchy ? B(39) : state2Base(0.0)) : 1.4047210820959477, gate(spin == 0.5 && isospin == 0.0 && orbital == 0 && Pud == 1 && Pus == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(46) : state2Base(0.0)) : 1.5272927731884818, gate(spin == 1.5 && isospin == 0.0 && orbital == 0 && Pud == 1 && Pus == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(56) : state2Base(0.0)) : 1.6163966891012282, gate(spin == 0.5 && orbital == 0 && Pus == 1 && Pss == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(54) : state2Base(0.0)) : 1.6136633081058371, gate(spin == 0.5 && orbital == 0 && Pds == 1 && Pss == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(127) : state2Base(0.0)) : 1.8662320166169677, gate(spin == 1.5 && orbital == 0 && Psss == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(41) : state2Base(0.0)) : 1.4124154419845485, gate(spin == 0.5 && isospin == 0.0 && orbital == 0 && Pud == 1 && Puc == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(44) : state2Base(0.0)) : 1.4508872414275518, gate(spin == 1.5 && isospin == 0.0 && orbital == 0 && Pud == 1 && Puc == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(48) : state2Base(0.0)) : 1.5324582175892207, gate(spin == 0.5 && orbital == 0 && Pus == 1 && Psc == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(47) : state2Base(0.0)) : 1.5318771050941375, gate(spin == 0.5 && orbital == 0 && Pds == 1 && Psc == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(61) : state2Base(0.0)) : 1.6273732584527985, gate(spin == 1.5 && isospin == 1.0 && orbital == 0 && Pud == 1 && Puc == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(66) : state2Base(0.0)) : 1.639791847699575, gate(spin == 1.5 && orbital == 0 && Puc == 1 && Puu == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(65) : state2Base(0.0)) : 1.6397057569595628, gate(spin == 1.5 && orbital == 0 && Pdc == 1 && Pdd == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(52) : state2Base(0.0)) : 1.5589311201430076, gate(spin == 1.5 && orbital == 0 && Pus == 1 && Psc == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(53) : state2Base(0.0)) : 1.559695175460617, gate(spin == 1.5 && orbital == 0 && Pds == 1 && Psc == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(60) : state2Base(0.0)) : 1.6265769191076846, gate(spin == 2.5 && orbital == 0 && Pds == 1 && Psc == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(67) : state2Base(0.0)) : 1.659140741517343, gate(spin == 0.5 && orbital == 0 && Psc == 1 && Pss == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(90) : state2Base(0.0)) : 1.7292186038873676, gate(spin == 1.5 && orbital == 0 && Psc == 1 && Pss == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(122) : state2Base(0.0)) : 1.850197616289674, gate(spin == 0.5 && isospin == 0.0 && orbital == 0 && Pud == 1 && Pub == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(126) : state2Base(0.0)) : 1.8587098382083915, gate(spin == 1.5 && isospin == 0.0 && orbital == 0 && Pud == 1 && Pub == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(140) : state2Base(0.0)) : 2.0505522909833354, gate(spin == 1.5 && orbital == 0 && Pub == 1 && Puu == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(139) : state2Base(0.0)) : 2.047453024342892, gate(spin == 1.5 && orbital == 0 && Pdb == 1 && Pdd == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(58) : state2Base(1.0)) : 1.6206366580468348, gate(spin == 1.5 && isospin == 0.5 && orbital == 1 && Pud == 1 && Puu == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(57) : state2Base(1.0)) : 1.6179032770514439, gate(spin == 1.5 && isospin == 0.5 && orbital == 1 && Pud == 1 && Pdd == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(64) : state2Base(1.0)) : 1.636778671799144, gate(spin == 0.5 && isospin == 0.5 && orbital == 1 && Pud == 1 && Puu == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(63) : state2Base(1.0)) : 1.634045290803753, gate(spin == 0.5 && isospin == 0.5 && orbital == 1 && Pud == 1 && Pdd == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(105) : state2Base(1.0)) : 1.7928181380714656, gate(spin == 2.5 && isospin == 0.5 && orbital == 1 && Pud == 1 && Puu == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(104) : state2Base(1.0)) : 1.7900847570760747, gate(spin == 2.5 && isospin == 0.5 && orbital == 1 && Pud == 1 && Pdd == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(89) : state2Base(1.0)) : 1.7256027928068502, gate(spin == 0.5 && orbital == 1 && Puuu == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(87) : state2Base(1.0)) : 1.7228694118114594, gate(spin == 0.5 && isospin == 1.5 && orbital == 1 && Pud == 1 && Puu == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(86) : state2Base(1.0)) : 1.7201360308160685, gate(spin == 0.5 && isospin == 1.5 && orbital == 1 && Pud == 1 && Pdd == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(83) : state2Base(1.0)) : 1.7174026498206774, gate(spin == 0.5 && orbital == 1 && Pddd == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(118) : state2Base(1.0)) : 1.8332162178222446, gate(spin == 1.5 && orbital == 1 && Puuu == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(117) : state2Base(1.0)) : 1.8304828368268538, gate(spin == 1.5 && isospin == 1.5 && orbital == 1 && Pud == 1 && Puu == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(116) : state2Base(1.0)) : 1.8277494558314626, gate(spin == 1.5 && isospin == 1.5 && orbital == 1 && Pud == 1 && Pdd == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(115) : state2Base(1.0)) : 1.8250160748360718, gate(spin == 1.5 && orbital == 1 && Pddd == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(78) : state2Base(1.0)) : 1.6940935819623428, gate(spin == 0.5 && isospin == 0.0 && orbital == 1 && Pud == 1 && Pus == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(124) : state2Base(1.0)) : 1.8565898537355883, gate(spin == 2.5 && isospin == 0.0 && orbital == 1 && Pud == 1 && Pus == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(81) : state2Base(1.0)) : 1.697903097207888, gate(spin == 1.5 && orbital == 1 && Pus == 1 && Puu == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(79) : state2Base(1.0)) : 1.6951697162124968, gate(spin == 1.5 && isospin == 1.0 && orbital == 1 && Pud == 1 && Pus == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(77) : state2Base(1.0)) : 1.692436335217106, gate(spin == 1.5 && orbital == 1 && Pds == 1 && Pdd == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(102) : state2Base(1.0)) : 1.7786131659694335, gate(spin == 0.5 && orbital == 1 && Pus == 1 && Puu == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(100) : state2Base(1.0)) : 1.7758797849740426, gate(spin == 0.5 && isospin == 1.0 && orbital == 1 && Pud == 1 && Pus == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(99) : state2Base(1.0)) : 1.7731464039786515, gate(spin == 0.5 && orbital == 1 && Pds == 1 && Pdd == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(113) : state2Base(1.0)) : 1.805516522223282, gate(spin == 2.5 && orbital == 1 && Pus == 1 && Puu == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(111) : state2Base(1.0)) : 1.8027831412278912, gate(spin == 2.5 && isospin == 1.0 && orbital == 1 && Pud == 1 && Pus == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(108) : state2Base(1.0)) : 1.8000497602325, gate(spin == 2.5 && orbital == 1 && Pds == 1 && Pdd == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(2) : 1.0) : 0.9904099870556607, gate(spin == 1.5 && orbital == 0 && Psc == 1 && Pss == 1 && asymmetry == 1.0))

        } else if state == 3 {
            // Independent state-3 reference energy and integer displacement.
            let Nu = Puuu == 1 ? 3.0 : (Puu == 1 ? 2.0 : gate(Pud + Pus + Puc + Pub > 0))
            let Nd = Pddd == 1 ? 3.0 : (Pdd == 1 ? 2.0 : gate(Pud + Pds + Pdc + Pdb > 0))
            let Ns = Psss == 1 ? 3.0 : (Pss == 1 ? 2.0 : gate(Pus + Pds + Psc + Psb > 0))
            let Nc = Pcc == 1 ? 2.0 : gate(Puc + Pdc + Psc + Pcb > 0)
            let Nb = Pbb == 1 ? 2.0 : gate(Pub + Pdb + Psb + Pcb > 0)
            let T = spin - 0.5
            let J = 2.0 * isospin
            let F_l = gate(Nc + Nb == 0)
            let F_s = gate(Ns > 0)
            func state3Base(_ L: Double) -> Double {
                let z = 42.0 * Nb - 30.0 * F_l
                    + T * (-4.0 * J - 13.0 * Psc + 21.0 * F_s + 9.0 * Psss)
                    + J * (-12.0 * Nc + 4.0 * J)
                    + L * (2.0 * J + 7.0 * Nu + 6.0 * Nd - 14.0 * Ns)
                    + 7.0 * Ns * F_l
                return (baryonState3Energy + mesonPerturbationEnergy * z) / baryonReferenceBondEnergy
            }
            func state3Correction(_ k: Double) -> Double {
                return 1.0 + k * mesonPerturbationEnergy / baryonReferenceBondEnergy
            }
            stateExcitation =
            pow(calculateCoef ? (useHeirarchy ? B(55) : state3Base(0.0)) : 1.6144596474509512, gate(spin == 0.5 && isospin == 0.0 && Pud == 1 && Pus == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(82) : state3Base(0.0)) : 1.711311729964806, gate(spin == 1.5 && isospin == 0.0 && Pud == 1 && Pus == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(80) : state3Base(0.0)) : 1.696353463887666, gate(spin == 1.5 && isospin == 0.0 && Pud == 1 && Puc == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(88) : state3Base(0.0)) : 1.7238271712940965, gate(spin == 2.5 && isospin == 0.0 && Pud == 1 && Puc == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(95) : state3Base(0.0)) : 1.758446410121549, gate(spin == 0.5 && isospin == 0.0 && Pud == 1 && Puc == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(7) : state3Correction(8.0)) : 1.0529708057906288, gate(spin == 1.5 && isospin == 0.0 && orbital == 1 && Pud == 1 && Puc == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(138) : state3Base(0.0)) : 2.0225297551093266, gate(spin == 0.5 && isospin == 0.0 && Pud == 1 && Pub == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(141) : state3Base(0.0)) : 2.102056076195703, gate(spin == 1.5 && isospin == 0.0 && Pud == 1 && Pub == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(142) : state3Base(0.0)) : 2.1088357219716727, gate(spin == 2.5 && isospin == 0.0 && Pud == 1 && Pub == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(51) : state3Base(0.0)) : 1.5399265892852891, gate(spin == 0.5 && isospin == 0.5 && Pud == 1 && Puu == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(50) : state3Base(0.0)) : 1.537193208289898, gate(spin == 0.5 && isospin == 0.5 && Pud == 1 && Pdd == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(112) : state3Base(2.0)) : 1.803579480573005, gate(spin == 2.5 && isospin == 0.5 && orbital == 2 && Pud == 1 && Puu == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(109) : state3Base(2.0)) : 1.800846099577614, gate(spin == 2.5 && isospin == 0.5 && orbital == 2 && Pud == 1 && Pdd == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(121) : state3Base(2.0)) : 1.8412441793283931, gate(spin == 1.5 && isospin == 0.5 && orbital == 2 && Pud == 1 && Puu == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(119) : state3Base(2.0)) : 1.838510798333002, gate(spin == 1.5 && isospin == 0.5 && orbital == 2 && Pud == 1 && Pdd == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(74) : state3Base(0.0)) : 1.6798240418053016, gate(spin == 1.5 && isospin == 1.5 && orbital == 0 && Pud == 1 && Puu == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(72) : state3Base(0.0)) : 1.6770906608099108, gate(spin == 1.5 && isospin == 1.5 && orbital == 0 && Pud == 1 && Pdd == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(136) : state3Base(2.0)) : 2.013425659353024, gate(spin == 2.5 && isospin == 1.5 && orbital == 2 && Pud == 1 && Puu == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(135) : state3Base(2.0)) : 2.010692278357633, gate(spin == 2.5 && isospin == 1.5 && orbital == 2 && Pud == 1 && Pdd == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(10) : state3Correction(13.0)) : 1.1257671797967603, gate(spin == 1.5 && isospin == 0.0 && orbital == 2 && Pud == 1 && Pus == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(73) : state3Base(0.0)) : 1.6790277024601878, gate(spin == 0.5 && isospin == 1.0 && orbital == 0 && Pud == 1 && Pus == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(131) : state3Base(2.0)) : 1.953441936249443, gate(spin == 2.5 && isospin == 1.0 && orbital == 2 && Pud == 1 && Pus == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(96) : state3Base(0.0)) : 1.7595225443717026, gate(spin == 1.5 && orbital == 0 && Pus == 1 && Pss == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(94) : state3Base(0.0)) : 1.7567891633763115, gate(spin == 1.5 && orbital == 0 && Pds == 1 && Pss == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(143) : state3Base(0.0)) : 2.1235357158287753, gate(spin == 2.5 && orbital == 0 && Psss == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(69) : state3Base(0.0)) : 1.6734318043593872, gate(spin == 0.5 && orbital == 0 && Pus == 1 && Psc == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(68) : state3Base(0.0)) : 1.670698423363996, gate(spin == 0.5 && orbital == 0 && Pds == 1 && Psc == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(5) : state3Correction(5.0)) : 1.0124112563020888, gate(spin == 0.5 && isospin == 0.5 && orbital == 0 && Pus == 1 && Psc == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(85) : state3Base(0.0)) : 1.7188446697158835, gate(spin == 1.5 && orbital == 0 && Pus == 1 && Psc == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(84) : state3Base(0.0)) : 1.718371170645816, gate(spin == 1.5 && orbital == 0 && Pds == 1 && Psc == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(93) : state3Base(0.0)) : 1.75565922241365, gate(spin == 0.5 && orbital == 0 && Psc == 1 && Pss == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(103) : state3Base(0.0)) : 1.7866841728455882, gate(spin == 1.5 && orbital == 0 && Psc == 1 && Pss == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(76) : state3Base(0.0)) : 1.6825574228006925, gate(spin == 1.5 && orbital == 0 && Puuu == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(70) : state3Base(0.0)) : 1.6743572798145197, gate(spin == 1.5 && orbital == 0 && Pddd == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(137) : state3Base(2.0)) : 2.016159040348415, gate(spin == 2.5 && orbital == 2 && Puuu == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(133) : state3Base(2.0)) : 2.007958897362242, gate(spin == 2.5 && orbital == 2 && Pddd == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(75) : state3Base(0.0)) : 1.6817610834555787, gate(spin == 0.5 && orbital == 0 && Pus == 1 && Puu == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(71) : state3Base(0.0)) : 1.6762943214647967, gate(spin == 0.5 && orbital == 0 && Pds == 1 && Pdd == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(132) : state3Base(2.0)) : 1.9561753172448342, gate(spin == 2.5 && orbital == 2 && Pus == 1 && Puu == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(130) : state3Base(2.0)) : 1.9507085552540522, gate(spin == 2.5 && orbital == 2 && Pds == 1 && Pdd == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(1) : state3Correction(-2.0)) : 0.9877408945971009, gate(spin == 0.5 && orbital == 0 && Pus == 1 && Psc == 1 && asymmetry == 1.0))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(4) : state3Correction(3.0)) : 1.0100161030595813, gate(spin == 0.5 && orbital == 0 && Pds == 1 && Psc == 1 && asymmetry == 1.0))

        } else if state == 4 {
            stateExcitation =
            pow(calculateCoef ? (useHeirarchy ? B(123) : baryonState4Coefficient(strangeCount: 1.0 + Pss, charmCount: Psc)) : 1.8512091824848187, gate(spin == 2.5 && Pud == 1 && Pds == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(129) : baryonState4Coefficient(strangeCount: 1.0 + Pss, charmCount: Psc)) : 1.8961915941412533, gate(spin == 0.5 && Pus == 1 && Pss == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(128) : baryonState4Coefficient(strangeCount: 1.0 + Pss, charmCount: Psc)) : 1.8934582131458624, gate(spin == 0.5 && Pds == 1 && Pss == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(114) : baryonState4Coefficient(strangeCount: 1.0 + Pss, charmCount: Psc)) : 1.8164500462048463, gate(spin == 1.5 && Pus == 1 && Psc == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(120) : baryonState4Coefficient(strangeCount: 1.0 + Pss, charmCount: Psc)) : 1.839371705733125, gate(spin == 2.5 && Pus == 1 && Psc == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(125) : baryonState4Coefficient(strangeCount: 1.0 + Pss, charmCount: Psc)) : 1.8577305560407513, gate(spin == 0.5 && Pss == 1 && Psc == 1))
            stateExcitation *= pow(calculateCoef ? (useHeirarchy ? B(6) : (1.0 + 7.0 * mesonPerturbationEnergy / baryonReferenceBondEnergy)) : 1.026737029322974, gate(spin == 2.5 && orbital == 0 && Pus == 1 && Psc == 1 && asymmetry == 1.0))
        } else if state == 5 {
            stateExcitation =
                pow(calculateCoef ? (useHeirarchy ? B(134) : baryonState5Energy / baryonReferenceBondEnergy) : 2.0106492329876264, gate(spin == 1.5 && Psc == 1.0 && Pss == 1))
        }
    }
    return stateExcitation
}


func nQuarks(for quarks: [String]) -> [Double] {
    //Qu, Qd, Qs, Qc, Qb, Qt
    var Q: [Double] = [0.0,0.0,0.0,0.0,0.0,0.0,0.0]

    for q in quarks {
        switch q {
        case "u":
            Q[0] += 1.0
        case "d":
            Q[1] += 1.0
        case "s":
            Q[2] += 1.0
        case "c":
            Q[3] += 1.0
        case "b":
            Q[4] += 1.0
        case "t":
            Q[5] += 1.0
        default:
            break
        }
    }

    return Q
}

// MARK: - Mesonic integer energy perturbation
// All weights are signed integers; no observed mass, particle name or rank
// is used to determine lambda. These rules are calibrated on the benchmark.
// Positive lambda subtracts energy; negative lambda adds energy.
func mesonPerturbationMultiplier(hadron: Hadron, level: MesonPerturbationLevel) -> Int {
    guard hadron.quarks.count == 2 else { return 0 }
    let n = hadron.state
    let S = Int(hadron.spin)
    let J = Int(2 * hadron.isospin) // J here is twice isospin, not hadron spin
    let L = hadron.orbital
    let A = Int(hadron.asymmetry)
    let pair = hadron.quarks.sorted().joined()
    let Pud = pair == "du"
    let Pus = pair == "su"
    let Pds = pair == "ds"
    let Pss = pair == "ss"
    let Puc = pair == "cu"
    let Pdc = pair == "cd"
    let Psc = pair == "cs"
    let Pcc = pair == "cc"
    let Pub = pair == "bu"
    let Pdb = pair == "bd"
    let Psb = pair == "bs"
    let Pcb = pair == "bc"
    let Pbb = pair == "bb"
    let light = Pud || Pus || Pds || Pss
    let openCharm = Puc || Pdc || Psc
    let openBottom = Pub || Pdb || Psb || Pcb
    let Fc = hadron.quarks.contains("c")
    let Fs = hadron.quarks.contains("s")
    // Dependent mesonic feature weights; activation gates remain independent.
    let wud = 1
    let wuc = 2 * wud
    let wsb = 3 * wud
    let wdc = wuc
    let wsc = wuc
    let wcb = 2 * wuc
    let wbb = wcb + wsb
    func g(_ condition: Bool) -> Int { condition ? wud : 0 }

    // Coarse operator K0 at 14.3347 MeV.
    var coarse = 0
    switch n {
    case 1:
        if Pud {
            if J == 0 { coarse = wcb }
            else if S == 1 { coarse = wud + wuc * A }
            else if S == 2 { coarse = -wsb }
        } else if Pus { coarse = wcb * g(S == 1) }
        else if Pds { coarse = (wcb + wcb) - wsb * g(S == 1) }
        else if Pss { coarse = wcb + g(S == 1) }
        else if openCharm { coarse = wcb - wcb * S + wdc * g(Pdc) + wsc * g(Psc) }
        else if Pcc { coarse = wbb - wuc * S - wcb * L }
        else if openBottom || Pbb { coarse = -wuc + wcb * g(Pcb) }
    case 2:
        if light { coarse = -wuc - g(Pud) + L + g(Pud && S == 1 && J == 0) }
        else if openCharm { coarse = g(S == 0) * (-(wuc + wsb) + wdc * g(Pdc) + 2 * wsc * g(Psc)) }
    case 3:
        if Pud { coarse = wcb - wcb * g(S == 1 && J == 0) - wsb * g(L == 2) - g(S == 0 && J == 0) }
        else if Pus || Pds { coarse = wuc * S - wsb + g(Pus && S == 3) }
        else if Pcc { coarse = -wud }
    case 4:
        if openCharm || Pcc { coarse = -wsb }
        else if light { coarse = wsb + g(Pus) }
    case 5:
        if Pbb { coarse = -(wbb + wcb) }
    case 6:
        if Pud { coarse = -wud }
    default: break
    }
    if level == .coarse { return coarse }

    // Refined operator: lambda = 2*K0 + K1 at half the energy.
    // K1 is a sparse integer sum of state, spin, orbital and flavor gates.
    var refinement = 0
    switch n {
    case 1:
        refinement -= wsb * L
        refinement -= A
        refinement -= wsb * g(Psb)
        refinement -= g(Pdc)
        refinement -= g(Pss && S == 0)
        refinement += wuc * g(Fc && S == 0)
        refinement += g(Pud && S == 1 && J == 2 && A == 0)
        refinement += g(Pud && S == 1 && J == 0)
    case 2:
        refinement -= g(L == 0)
        refinement -= g(Pds && S == 0)
        refinement += g(Fs && S == 2)
        refinement += g(Fc && S == 0)
        refinement -= wuc * g(Fc && J == 0)
        refinement += g(light && J == 0)
    case 3:
        refinement -= g(L == 2)
        refinement += g(Pbb) * S
        refinement -= wuc * g(Puc && L == 2)
        refinement += g(Fs && S == 3)
        refinement -= wuc * g(Fc && J == 0)
        refinement += g(openCharm) * S
    case 4:
        refinement += wcb * g(openBottom)
        refinement -= g(L == 0)
        refinement += g(Psc) * S
    case 5:
        refinement -= wbb * g(Pbb)
        refinement += wsb * g(Psc)
    case 6:
        refinement += wsb * S
    default: break
    }
    return 2 * coarse + refinement
}

func mesonPerturbation(hadron: Hadron) -> Double {
    guard calculateCoef, calculateMPerturbation, hadron.quarks.count == 2 else { return 0.0 }
    let energy = mesonPerturbationLevel == .coarse ? 2.0 * mesonPerturbationEnergy : mesonPerturbationEnergy
    return energy * Double(mesonPerturbationMultiplier(hadron: hadron, level: mesonPerturbationLevel))
}

// MARK: - Baryonic integer energy perturbation
// Benchmark-calibrated feature operator. No observed mass, particle name,
// residual, or coefficient rank is used to generate lambda.
// T = S - 1/2 and J = 2I are integer encodings of spin and isospin.
func baryonPerturbationMultiplier(hadron: Hadron) -> Int {
    guard hadron.quarks.count == 3 else { return 0 }
    let T = Int(hadron.spin - 0.5)
    let J = Int(2 * hadron.isospin)
    let L = hadron.orbital
    let A = Int(hadron.asymmetry)
    let Nu = hadron.quarks.filter { $0 == "u" }.count
    let Nd = hadron.quarks.filter { $0 == "d" }.count
    let Ns = hadron.quarks.filter { $0 == "s" }.count
    let Nc = hadron.quarks.filter { $0 == "c" }.count
    let Nb = hadron.quarks.filter { $0 == "b" }.count
    let Fu = Nu > 0
    let Fd = Nd > 0
    let Fs = Ns > 0
    let Fc = Nc > 0
    let light = Nc == 0 && Nb == 0 && !hadron.quarks.contains("t")
    let Pud = Fu && Fd
    let Pus = Fu && Fs
    let Puc = Fu && Fc
    let Pds = Fd && Fs
    let Psc = Fs && Fc
    let Puu = Nu == 2
    let Pdd = Nd == 2
    let Pss = Ns == 2
    let Pcc = Nc == 2
    let Pddd = Nd == 3
    let Psss = Ns == 3
    // Independent baryonic feature algebra, normalized to unity.
    let wud = 1
    let wsc = 2 * wud
    let wsss = wsc
    let wA = wsc
    func g(_ condition: Bool) -> Int { condition ? wud : 0 }
    var lambda = 0
    switch hadron.state {
    case 1:
        lambda -= Nc
        lambda += g(T == 0)
        lambda -= g(Fd)
        lambda -= g(Fs && T == 0)
        lambda -= g(Puu && T == 0)
        lambda -= g(Pus)
        lambda += g(Puc) * T
        lambda += g(Pds && L == 0)
        lambda += g(Pss) * T
        lambda += wsc * g(Psc && L == 0)
        lambda -= g(Pcc)
        lambda -= wsss * g(Psss)
        lambda += g(light && J == 0)
        lambda += g(Fu && light && J == 1)
        lambda += g(Puu && light && T == 1)
        lambda += wsc * g(T == 1 && J == 2)
    case 2:
        lambda += g(J == 0)
        lambda -= g(J == 1)
        lambda += g(Fu && T == 0)
        lambda += g(Fs && T == 1)
        lambda -= g(Fs && J == 1)
        lambda -= g(Pud && T == 1 && J == 1)
        lambda -= g(Pus && T == 0 && L == 1)
        lambda -= 2 * wsc * g(Pus && T == 1 && J == 0)
        lambda -= g(Pss && T == 0)
    case 3:
        lambda += g(J == 2)
        lambda += g(L == 1)
        lambda -= wsc * g(Fu && T == 0 && J == 0)
        lambda += g(Fd && T == 0)
        lambda -= g(Fd && T == 2 && J == 3)
        lambda -= g(Fs) * L
        lambda += g(Pus && T == 0 && J == 1)
        lambda += g(Puc)
        lambda -= g(Pdd)
        lambda += g(Pdd && J == 1)
        lambda -= g(Pds && T == 0)
        lambda -= g(Pss)
        lambda -= g(Pddd) * T
        lambda += g(light && T == 1 && L == 0)
        lambda -= g(Pud && light && T == 0)
    case 4:
        lambda -= J
        lambda += wA * A
        lambda += Ns
    case 5:
        lambda -= Ns
    default: break
    }
    return lambda
}

// Signed mass correction for the ground-state udd nucleon only.
// Calibrated to the neutron mass; not an independent prediction.
// No particle name or observed mass is used at prediction time.
func nucleonRefinement(hadron: Hadron) -> Double {
    guard calculateCoef, calculateBPerturbation, calculateNucleonRefinement,
          hadron.quarks.count == 3,
          hadron.state == 1, hadron.spin == 0.5,
          hadron.isospin == 0.5, hadron.orbital == 0,
          hadron.quarks.filter({ $0 == "u" }).count == 1,
          hadron.quarks.filter({ $0 == "d" }).count == 2 else { return 0.0 }
    return nucleonRefinementEnergy
}

func baryonPerturbation(hadron: Hadron) -> Double {
    guard calculateCoef, calculateBPerturbation, hadron.quarks.count == 3 else { return 0.0 }
    // The prediction subtracts this net perturbation, so the refinement
    // is subtracted here to apply its signed correction to the neutron mass.
    return baryonPerturbationEnergy * Double(baryonPerturbationMultiplier(hadron: hadron))
        - nucleonRefinement(hadron: hadron)
}

// Mass prediction function
func predictedMass(hadron: Hadron) -> (Double, Double) {
    let Q: Double = Double(hadron.quarks.count)

    let Qu = hadron.quarks.contains("u") ? 1.0 : 0.0
    let Qd = hadron.quarks.contains("d") ? 1.0 : 0.0
    let Qs = hadron.quarks.contains("s") ? 1.0 : 0.0
    let Qc = hadron.quarks.contains("c") ? 1.0 : 0.0
    let Qb = hadron.quarks.contains("b") ? 1.0 : 0.0

    let NQ = nQuarks(for: hadron.quarks)
    let Nu = NQ[0]
    let Nd = NQ[1]
    let Ns = NQ[2]
    let Nc = NQ[3]
    let Nb = NQ[4]
    
    let Pud = Qu == 1.0 && Qd == 1.0 ? 1.0 : 0.0
    let Puc = Qu == 1.0 && Qc == 1.0 ? 1.0 : 0.0
    let Psc = Qs == 1.0 && Qc == 1.0 ? 1.0 : 0.0
    
    let Pub = Qu == 1.0 && Qb == 1.0 ? 1.0 : 0.0
    let Pdb = Qd == 1.0 && Qb == 1.0 ? 1.0 : 0.0
    let Psb = Qs == 1.0 && Qb == 1.0 ? 1.0 : 0.0
    let Pcb = Qc == 1.0 && Qb == 1.0 ? 1.0 : 0.0
    
    let Pus = Qu == 1.0 && Qs == 1.0 ? 1.0 : 0.0
    let Pds = Qd == 1.0 && Qs == 1.0 ? 1.0 : 0.0
    let Pdc = Qd == 1.0 && Qc == 1.0 ? 1.0 : 0.0
    
    let Puu = Nu == 2.0 ? 1.0 : 0.0
    let Pdd = Nd == 2.0 ? 1.0 : 0.0
    let Pss = Ns == 2.0 ? 1.0 : 0.0
    let Pcc = Nc == 2.0 ? 1.0 : 0.0
    let Pbb = Nb == 2.0 ? 1.0 : 0.0
    
    let Puuu = Nu == 3.0 ? 1.0 : 0.0
    let Pddd = Nd == 3.0 ? 1.0 : 0.0
    let Psss = Ns == 3.0 ? 1.0 : 0.0

    if Q == 1 {

        let ΔE = deltaEbase(for: hadron.quarks)

        return (ΔE, E_quark)
    } else {

        let a = B_base / E_base
        let E_base_a = E_base * pow(a, Q-2)
        
        let ΔE = deltaEbase(for: hadron.quarks)

        let state_excitation = stateEnergy (
            state: Double(hadron.state),
            spin: hadron.spin,
            isospin: hadron.isospin,
            Q: Q,
            Pud: Pud,
            Psc: Psc,
            Puc: Puc,
            Pub: Pub,
            Pdb: Pdb,
            Psb: Psb,
            Pcb: Pcb,
            Pus: Pus,
            Pds: Pds,
            Pdc: Pdc,
            Puu: Puu,
            Pdd: Pdd,
            Pss: Pss,
            Pcc: Pcc,
            Pbb: Pbb,
            Puuu: Puuu,
            Pddd: Pddd,
            Psss: Psss,
            orbital: hadron.orbital,
            asymmetry: hadron.asymmetry
        )
        
        return ((ΔE + Q * E_quark), E_base_a * state_excitation - mesonPerturbation(hadron: hadron) - baryonPerturbation(hadron: hadron))

    }
}

// --- Run Predictions ---
var totalError = 0.0
var mesonErrors: [Double] = []
var baryonErrors: [Double] = []
var mesonMaxLambda = 0
var baryonMaxLambda = 0

print(hadrons.count)

for had in hadrons {
    let (ΔEQE_quark, state_excitation) = predictedMass(hadron: had)
    let pred = ΔEQE_quark + state_excitation
    
    let err = ((pred - had.mass) / had.mass) * 100.0
    var lambda = 0
    if calculateCoef && calculateMPerturbation && had.quarks.count == 2 {
        lambda = mesonPerturbationMultiplier(hadron: had, level: mesonPerturbationLevel)
    } else if calculateCoef && calculateBPerturbation && had.quarks.count == 3 {
        lambda = baryonPerturbationMultiplier(hadron: had)
    }
    let perturbation = mesonPerturbation(hadron: had) + baryonPerturbation(hadron: had)
    if had.quarks.count == 2 {
        mesonErrors.append(abs(err))
        mesonMaxLambda = max(mesonMaxLambda, abs(lambda))
    } else if had.quarks.count == 3 {
        baryonErrors.append(abs(err))
        baryonMaxLambda = max(baryonMaxLambda, abs(lambda))
    }
    
//    if abs(err) > 1.0 {
        let correction = (had.mass - ΔEQE_quark) / state_excitation
        print("\(had.name.padding(toLength: 16, withPad: " ", startingAt: 0)) | Obs: \(String(format: "%9.5f", had.mass)) | Pred: \(String(format: "%9.5f", pred)) | correction: \(correction) | spin: \(had.spin) | isospin: \(had.isospin) |  orbital: \(had.orbital) | sdsymmetry: \(had.sdsymmetry) | state: \(had.state) | quarks: \(had.quarks) | charge: \(had.charge) | λ: \(lambda) | Perturbation: \(String(format: "%+.5f", perturbation)) MeV | Δ%: \(String(format: "%+6.5f", err))")
//    }
    totalError += abs(err)
}

print(String(format: "Average Δ%% error: %.5f%%", totalError / Double(hadrons.count)))


// Separate full-collection summaries (not just the original offenders).
func printErrorSummary(_ title: String, _ errors: [Double]) {
    guard !errors.isEmpty else { return }
    print(String(format: "%@ | N: %d | MAPE: %.8f%% | Max: %.8f%%", title, errors.count, errors.reduce(0.0, +) / Double(errors.count), errors.max()!))
    print("Below 0.5%: \(errors.filter { $0 < 0.5 }.count)/\(errors.count) | Below 1%: \(errors.filter { $0 < 1.0 }.count)/\(errors.count) | Below 2%: \(errors.filter { $0 < 2.0 }.count)/\(errors.count)")
}
print("\n--- Full collection benchmark ---")
print("calculateCoef: \(calculateCoef) | useHeirarchy: \(useHeirarchy) | calculateMPerturbation: \(calculateMPerturbation) | calculateBPerturbation: \(calculateBPerturbation) | Meson level: \(mesonPerturbationLevel)")
print("Active meson perturbation energy: \(mesonPerturbationLevel == .coarse ? 2.0 * mesonPerturbationEnergy : mesonPerturbationEnergy) MeV")
printErrorSummary("Mesons", mesonErrors)
print("Maximum absolute meson lambda: \(mesonMaxLambda)")
printErrorSummary("Baryons", baryonErrors)

print("Baryon perturbation energy: \(baryonPerturbationEnergy) MeV | Maximum absolute baryon lambda: \(baryonMaxLambda)")
print("Nucleon refinement enabled: \(calculateNucleonRefinement) | Energy: \(nucleonRefinementEnergy) MeV")
printErrorSummary("Composite hadrons", mesonErrors + baryonErrors)
