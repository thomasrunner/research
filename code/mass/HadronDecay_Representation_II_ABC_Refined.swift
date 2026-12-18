//
//  HadronDecay_Representation_II_ABC_AllHadrons.swift
//
//  Created by Thomas Lock on Jun 2 2025
//  Based on Paper > https://zenodo.org/records/15596490


import SwiftUI
import Charts
import PlaygroundSupport
import Foundation

let hadrons: [Hadron] = [

    // Mesons
    Hadron(name: "Pi+", mass: 139.57039, spin: 0.0, isospin: 1.0, quarks: ["u", "d"], state: 1, charge: 1.0, constituentTypes: [0,1], isospin3: 1.0, decayTime: 2.6033e-8, cp: 0), 
    Hadron(name: "Pi-", mass: 139.57039, spin: 0.0, isospin: 1.0, quarks: ["u", "d"], state: 1, charge: -1.0, constituentTypes: [1,0], isospin3: -1.0, decayTime: 2.6033e-8, cp: 0), 
    Hadron(name: "Pi0", mass: 134.9766, spin: 0.0, isospin: 1.0, quarks: ["u", "d"], state: 1, charge: 0.0, constituentTypes: [2, 2], isospin3: 0.0, decayTime: 8.52e-17, cp: -1), 
    Hadron(name: "K+", mass: 493.677, spin: 0.0, isospin: 0.5, quarks: ["u", "s"], state: 1, charge: 1.0, constituentTypes: [0,1], isospin3: 0.5, decayTime: 1.2380e-8, cp: 0), 
    Hadron(name: "K-", mass: 493.677, spin: 0.0, isospin: 0.5, quarks: ["u", "s"], state: 1, charge: -1.0, constituentTypes: [1,0], isospin3: -0.5, decayTime: 1.2380e-8, cp: 0), 
    Hadron(name: "K0", mass: 497.611, spin: 0.0, isospin: 0.5, quarks: ["d", "s"], state: 1, charge: 0.0, constituentTypes: [0,1], isospin3: -0.5, decayTime: 5.116e-8, cp: 0), 
    Hadron(name: "K̄0", mass: 497.611, spin: 0.0, isospin: 0.5, quarks: ["d", "s"], state: 1, charge: 0.0, constituentTypes: [1,0], isospin3: 0.5, decayTime: 5.116e-8, cp: 0), 
    Hadron(name: "K0_S", mass: 497.611, spin: 0.0, isospin: 0.5, quarks: ["d", "s"], state: 1, charge: 0.0, constituentTypes: [2, 2], isospin3: 0.5, decayTime: 8.9598e-11, cp: 1), 
    Hadron(name: "K0_L", mass: 497.611, spin: 0.0, isospin: 0.5, quarks: ["d", "s"], state: 1, charge: 0.0, constituentTypes: [2, 2], isospin3: 0.5, decayTime: 5.116e-8, cp: 0), 
    Hadron(name: "Eta", mass: 547.862, spin: 0.0, isospin: 0.0, quarks: ["u", "d"], state: 1, charge: 0.0, constituentTypes: [2, 2], isospin3: 0.0, decayTime: 5.0e-19, cp: 0), 
    Hadron(name: "Rho0", mass: 775.26, spin: 1.0, isospin: 1.0, quarks: ["u", "d"], state: 1, charge: 0.0, constituentTypes: [2, 2], asymmetry: 1.0, isospin3: 0.0, decayTime: 4.4e-24, cp: 0), 
    Hadron(name: "Rho+", mass: 775.11, spin: 1.0, isospin: 1.0, quarks: ["u", "d"], state: 1, charge: 1.0, constituentTypes: [0,1], isospin3: 1.0, decayTime: 4.5e-24, cp: 0), 
    Hadron(name: "Rho-", mass: 775.11, spin: 1.0, isospin: 1.0, quarks: ["u", "d"], state: 1, charge: -1.0, constituentTypes: [1,0], isospin3: -1.0, decayTime: 4.5e-24, cp: 0), 
    Hadron(name: "Omega", mass: 782.66, spin: 1.0, isospin: 0.0, quarks: ["u", "d"], state: 1, charge: 0.0, constituentTypes: [2, 2], isospin3: 0.0, decayTime: 7.58309e-23, cp: 0), // PDG M001W/2026; hbar / total width
    Hadron(name: "K*+", mass: 891.88, spin: 1.0, isospin: 0.5, quarks: ["u", "s"], state: 1, charge: 1.0, constituentTypes: [0,1], isospin3: 0.5, decayTime: 1.3582e-23, cp: 0), // PDG M018W1/2026; hbar / total width
    Hadron(name: "K*-", mass: 891.88, spin: 1.0, isospin: 0.5, quarks: ["u", "s"], state: 1, charge: -1.0, constituentTypes: [1,0], isospin3: -0.5, decayTime: 1.3582e-23, cp: 0), // PDG M018W1/2026; hbar / total width
    Hadron(name: "K*0", mass: 895.56, spin: 1.0, isospin: 0.5, quarks: ["d", "s"], state: 1, charge: 0.0, constituentTypes: [0,1], isospin3: -0.5, decayTime: 1.39823e-23, cp: 0), // PDG M018W2/2026; hbar / total width
    Hadron(name: "K*0bar", mass: 895.56, spin: 1.0, isospin: 0.5, quarks: ["d", "s"], state: 1, charge: 0.0, constituentTypes: [1,0], isospin3: 0.5, decayTime: 1.39823e-23, cp: 0), // PDG M018W2/2026; hbar / total width
    Hadron(name: "EtaPrime", mass: 957.78, spin: 0.0, isospin: 0.0, quarks: ["s", "s"], state: 1, charge: 0.0, constituentTypes: [0,1], isospin3: 0.0, decayTime: 3.50113e-21, cp: 1), // PDG M002W: hbar / 0.188 MeV; corrected original lifetime
    Hadron(name: "a0(980)+", mass: 980.0, spin: 0.0, isospin: 1.0, quarks: ["u", "d"], state: 6, charge: 1.0, constituentTypes: [0,1], isospin3: 1.0, decayTime: 8.77616e-24, cp: 0), // PDG M036W1/2026; width range 50 to 100 MeV; representative lifetime from central width
    Hadron(name: "a0(980)0", mass: 980.0, spin: 0.0, isospin: 1.0, quarks: ["u", "d"], state: 6, charge: 0.0, constituentTypes: [2, 2], isospin3: 0.0, decayTime: 8.77616e-24, cp: 0), // PDG M036W1/2026; width range 50 to 100 MeV; representative lifetime from central width
    Hadron(name: "a0(980)-", mass: 980.0, spin: 0.0, isospin: 1.0, quarks: ["u", "d"], state: 6, charge: -1.0, constituentTypes: [1,0], isospin3: -1.0, decayTime: 8.77616e-24, cp: 0), // PDG M036W1/2026; width range 50 to 100 MeV; representative lifetime from central width
    Hadron(name: "Phi", mass: 1019.46, spin: 1.0, isospin: 0.0, quarks: ["s", "s"], state: 1, charge: 0.0, constituentTypes: [0,1], isospin3: 0.0, decayTime: 1.5e-22, cp: 0), 
    Hadron(name: "f2(1270)", mass: 1275.4, spin: 2.0, isospin: 0.0, quarks: ["u", "d"], state: 2, charge: 0.0, constituentTypes: [2, 2], isospin3: 0.0, decayTime: 3.52826e-24, cp: 0), // PDG M005W/2026; hbar / total width
    Hadron(name: "Eta(1295)", mass: 1294.0, spin: 0.0, isospin: 0.0, quarks: ["u", "d"], state: 2, charge: 0.0, constituentTypes: [2, 2], isospin3: 0.0, decayTime: 1.18953e-23, cp: 0), // PDG M037W/2026; hbar / total width
    Hadron(name: "a2(1320)+", mass: 1318.2, spin: 2.0, isospin: 1.0, quarks: ["u", "d"], state: 1, charge: 1.0, constituentTypes: [0,1], isospin3: 1.0, decayTime: 6.15151e-24, cp: 0), // PDG M012W/2026; hbar / total width
    Hadron(name: "a2(1320)0", mass: 1318.2, spin: 2.0, isospin: 1.0, quarks: ["u", "d"], state: 1, charge: 0.0, constituentTypes: [2, 2], isospin3: 0.0, decayTime: 6.15151e-24, cp: 0), // PDG M012W/2026; hbar / total width
    Hadron(name: "a2(1320)-", mass: 1318.2, spin: 2.0, isospin: 1.0, quarks: ["u", "d"], state: 1, charge: -1.0, constituentTypes: [1,0], isospin3: -1.0, decayTime: 6.15151e-24, cp: 0), // PDG M012W/2026; hbar / total width
    Hadron(name: "Omega(1420)", mass: 1410.0, spin: 1.0, isospin: 0.0, quarks: ["u", "d"], state: 2, charge: 0.0, constituentTypes: [2, 2], isospin3: 0.0, decayTime: 2.2697e-24, cp: 0), // PDG M125W/2026; hbar / total width
    Hadron(name: "Rho(1450)+", mass: 1465.0, spin: 1.0, isospin: 1.0, quarks: ["u", "d"], state: 2, charge: 1.0, constituentTypes: [0,1], isospin3: 1.0, decayTime: 1.64553e-24, cp: 0), // PDG M105W0/2026; hbar / total width
    Hadron(name: "Rho(1450)0", mass: 1465.0, spin: 1.0, isospin: 1.0, quarks: ["u", "d"], state: 2, charge: 0.0, constituentTypes: [2, 2], isospin3: 0.0, decayTime: 1.64553e-24, cp: 0), // PDG M105W0/2026; hbar / total width
    Hadron(name: "Rho(1450)-", mass: 1465.0, spin: 1.0, isospin: 1.0, quarks: ["u", "d"], state: 2, charge: -1.0, constituentTypes: [1,0], isospin3: -1.0, decayTime: 1.64553e-24, cp: 0), // PDG M105W0/2026; hbar / total width
    Hadron(name: "a0(1450)+", mass: 1439.0, spin: 0.0, isospin: 1.0, quarks: ["u", "d"], state: 2, charge: 1.0, constituentTypes: [0,1], isospin3: 1.0, decayTime: 2.55121e-24, cp: 0), // PDG M149W/2026; hbar / total width
    Hadron(name: "a0(1450)0", mass: 1439.0, spin: 0.0, isospin: 1.0, quarks: ["u", "d"], state: 2, charge: 0.0, constituentTypes: [2, 2], isospin3: 0.0, decayTime: 2.55121e-24, cp: 0), // PDG M149W/2026; hbar / total width
    Hadron(name: "a0(1450)-", mass: 1439.0, spin: 0.0, isospin: 1.0, quarks: ["u", "d"], state: 2, charge: -1.0, constituentTypes: [1,0], isospin3: -1.0, decayTime: 2.55121e-24, cp: 0), // PDG M149W/2026; hbar / total width
    Hadron(name: "Omega(1650)", mass: 1670.0, spin: 1.0, isospin: 0.0, quarks: ["u", "d"], state: 3, charge: 0.0, constituentTypes: [2, 2], isospin3: 0.0, decayTime: 4.38808e-24, cp: 0), // PDG M126W/2026; hbar / total width
    Hadron(name: "Phi(1680)", mass: 1680.0, spin: 1.0, isospin: 0.0, quarks: ["s", "s"], state: 2, charge: 0.0, constituentTypes: [0,1], isospin3: 0.0, decayTime: 4.38808e-24, cp: 0), // PDG M067W1/2026; hbar / total width
    Hadron(name: "Rho3(1690)+", mass: 1688.8, spin: 3.0, isospin: 1.0, quarks: ["u", "d"], state: 3, charge: 1.0, constituentTypes: [0,1], isospin3: 1.0, decayTime: 4.09992e-24, cp: 0), // PDG M015W/2026; hbar / total width
    Hadron(name: "Rho3(1690)0", mass: 1688.8, spin: 3.0, isospin: 1.0, quarks: ["u", "d"], state: 3, charge: 0.0, constituentTypes: [2, 2], isospin3: 0.0, decayTime: 4.09992e-24, cp: 0), // PDG M015W/2026; hbar / total width
    Hadron(name: "Rho3(1690)-", mass: 1688.8, spin: 3.0, isospin: 1.0, quarks: ["u", "d"], state: 3, charge: -1.0, constituentTypes: [1,0], isospin3: -1.0, decayTime: 4.09992e-24, cp: 0), // PDG M015W/2026; hbar / total width
    Hadron(name: "Rho(1700)+", mass: 1720.0, spin: 1.0, isospin: 1.0, quarks: ["u", "d"], state: 3, charge: 1.0, constituentTypes: [0,1], isospin3: 1.0, decayTime: 2.63285e-24, cp: 0), // PDG M065W0/2026; hbar / total width
    Hadron(name: "Rho(1700)0", mass: 1720.0, spin: 1.0, isospin: 1.0, quarks: ["u", "d"], state: 3, charge: 0.0, constituentTypes: [2, 2], isospin3: 0.0, decayTime: 2.63285e-24, cp: 0), // PDG M065W0/2026; hbar / total width
    Hadron(name: "Rho(1700)-", mass: 1720.0, spin: 1.0, isospin: 1.0, quarks: ["u", "d"], state: 3, charge: -1.0, constituentTypes: [1,0], isospin3: -1.0, decayTime: 2.63285e-24, cp: 0), // PDG M065W0/2026; hbar / total width
    Hadron(name: "Eta(1760)", mass: 1751.0, spin: 0.0, isospin: 0.0, quarks: ["u", "d"], state: 3, charge: 0.0, constituentTypes: [2, 2], isospin3: 0.0, decayTime: 2.74521e-24, cp: 0), // PDG M114W/2026; hbar / total width
    Hadron(name: "Pi(1800)+", mass: 1810.0, spin: 0.0, isospin: 1.0, quarks: ["u", "d"], state: 3, charge: 1.0, constituentTypes: [0,1], isospin3: 1.0, decayTime: 3.05873e-24, cp: 0), // PDG M075W/2026; hbar / total width
    Hadron(name: "Pi(1800)0", mass: 1810.0, spin: 0.0, isospin: 1.0, quarks: ["u", "d"], state: 3, charge: 0.0, constituentTypes: [2, 2], isospin3: 0.0, decayTime: 3.05873e-24, cp: 0), // PDG M075W/2026; hbar / total width
    Hadron(name: "Pi(1800)-", mass: 1810.0, spin: 0.0, isospin: 1.0, quarks: ["u", "d"], state: 3, charge: -1.0, constituentTypes: [1,0], isospin3: -1.0, decayTime: 3.05873e-24, cp: 0), // PDG M075W/2026; hbar / total width
    Hadron(name: "Phi3(1850)", mass: 1854.0, spin: 3.0, isospin: 0.0, quarks: ["s", "s"], state: 3, charge: 0.0, constituentTypes: [0,1], isospin3: 0.0, decayTime: 7.57993e-24, cp: 0), // PDG M054W/2026; hbar / total width
    Hadron(name: "D0", mass: 1864.84, spin: 0.0, isospin: 0.5, quarks: ["c", "u"], state: 1, charge: 0.0, constituentTypes: [0,1], isospin3: -0.5, decayTime: 4.101e-13, cp: 0), 
    Hadron(name: "D̄0", mass: 1864.84, spin: 0.0, isospin: 0.5, quarks: ["c", "u"], state: 1, charge: 0.0, constituentTypes: [1,0], isospin3: 0.5, decayTime: 4.101e-13, cp: 0), 
    Hadron(name: "D+", mass: 1869.66, spin: 0.0, isospin: 0.5, quarks: ["c", "d"], state: 1, charge: 1.0, constituentTypes: [0,1], isospin3: 0.5, decayTime: 1.040e-12, cp: 0), 
    Hadron(name: "D-", mass: 1869.66, spin: 0.0, isospin: 0.5, quarks: ["c", "d"], state: 1, charge: -1.0, constituentTypes: [1,0], isospin3: -0.5, decayTime: 1.040e-12, cp: 0), 
    Hadron(name: "Ds+", mass: 1968.35, spin: 0.0, isospin: 0.0, quarks: ["c", "s"], state: 1, charge: 1.0, constituentTypes: [0,1], isospin3: 0.0, decayTime: 5.074e-13, cp: 0), 
    Hadron(name: "Ds-", mass: 1968.35, spin: 0.0, isospin: 0.0, quarks: ["c", "s"], state: 1, charge: -1.0, constituentTypes: [1,0], isospin3: 0.0, decayTime: 5.074e-13, cp: 0), 
    Hadron(name: "D*0", mass: 2006.86, spin: 1.0, isospin: 0.5, quarks: ["c", "u"], state: 1, charge: 0.0, constituentTypes: [0,1], isospin3: -0.5, decayTime: .nan, cp: 0), // PDG M061W/2026: lifetime > 3.13434e-22 s (limit only)
    Hadron(name: "D*0bar", mass: 2006.86, spin: 1.0, isospin: 0.5, quarks: ["c", "u"], state: 1, charge: 0.0, constituentTypes: [1,0], isospin3: 0.5, decayTime: .nan, cp: 0), // PDG M061W/2026: lifetime > 3.13434e-22 s (limit only)
    Hadron(name: "D*+", mass: 2010.27, spin: 1.0, isospin: 0.5, quarks: ["c", "d"], state: 1, charge: 1.0, constituentTypes: [0,1], isospin3: 0.5, decayTime: 7.89358e-21, cp: 0), // PDG M062W/2026; hbar / total width
    Hadron(name: "D*-", mass: 2010.27, spin: 1.0, isospin: 0.5, quarks: ["c", "d"], state: 1, charge: -1.0, constituentTypes: [1,0], isospin3: -0.5, decayTime: 7.89358e-21, cp: 0), // PDG M062W/2026; hbar / total width
    Hadron(name: "Ds*+", mass: 2112.20, spin: 1.0, isospin: 0.0, quarks: ["c", "s"], state: 1, charge: 1.0, constituentTypes: [0,1], isospin3: 0.0, decayTime: .nan, cp: 0), // PDG S074W/2026: lifetime > 3.46427e-22 s (limit only)
    Hadron(name: "Ds*-", mass: 2112.20, spin: 1.0, isospin: 0.0, quarks: ["c", "s"], state: 1, charge: -1.0, constituentTypes: [1,0], isospin3: 0.0, decayTime: .nan, cp: 0), // PDG S074W/2026: lifetime > 3.46427e-22 s (limit only)
    Hadron(name: "Eta(2225)", mass: 2221.0, spin: 0.0, isospin: 0.0, quarks: ["s", "s"], state: 4, charge: 0.0, constituentTypes: [0,1], isospin3: 0.0, decayTime: 3.55712e-24, cp: 0), // PDG M115W/2026; hbar / total width
    Hadron(name: "Ds0*(2317)+", mass: 2317.8, spin: 0.0, isospin: 0.0, quarks: ["c", "s"], state: 2, charge: 1.0, constituentTypes: [0,1], isospin3: 0.0, decayTime: .nan, cp: 0), // PDG M172W/2026: lifetime > 1.73214e-22 s (limit only)
    Hadron(name: "Ds0*(2317)-", mass: 2317.8, spin: 0.0, isospin: 0.0, quarks: ["c", "s"], state: 2, charge: -1.0, constituentTypes: [1,0], isospin3: 0.0, decayTime: .nan, cp: 0), // PDG M172W/2026: lifetime > 1.73214e-22 s (limit only)
    Hadron(name: "D0*(2300)0", mass: 2343.0, spin: 0.0, isospin: 0.5, quarks: ["c", "u"], state: 2, charge: 0.0, constituentTypes: [0,1], isospin3: -0.5, decayTime: 2.87087e-24, cp: 0), // PDG M252W/2026; hbar / total width
    Hadron(name: "D0*(2300)0bar", mass: 2343.0, spin: 0.0, isospin: 0.5, quarks: ["c", "u"], state: 2, charge: 0.0, constituentTypes: [1,0], isospin3: 0.5, decayTime: 2.87087e-24, cp: 0), // PDG M252W/2026; hbar / total width
    Hadron(name: "D0*(2400)+", mass: 2403.0, spin: 0.0, isospin: 0.5, quarks: ["c", "d"], state: 2, charge: 1.0, constituentTypes: [0,1], isospin3: 0.5, decayTime: 2.87087e-24, cp: 0), // PDG M252W/2026; hbar / total width
    Hadron(name: "D0*(2400)-", mass: 2403.0, spin: 0.0, isospin: 0.5, quarks: ["c", "d"], state: 2, charge: -1.0, constituentTypes: [1,0], isospin3: -0.5, decayTime: 2.87087e-24, cp: 0), // PDG M252W/2026; hbar / total width
    Hadron(name: "D1(2420)0", mass: 2420.1, spin: 1.0, isospin: 0.5, quarks: ["c", "u"], state: 2, charge: 0.0, constituentTypes: [0,1], isospin3: -0.5, decayTime: 2.1003e-23, cp: 0), // PDG M253W/2026; hbar / total width
    Hadron(name: "D1(2420)0bar", mass: 2420.1, spin: 1.0, isospin: 0.5, quarks: ["c", "u"], state: 2, charge: 0.0, constituentTypes: [1,0], isospin3: 0.5, decayTime: 2.1003e-23, cp: 0), // PDG M253W/2026; hbar / total width
    Hadron(name: "D1(2420)+", mass: 2423.4, spin: 1.0, isospin: 0.5, quarks: ["c", "d"], state: 2, charge: 1.0, constituentTypes: [0,1], isospin3: 0.5, decayTime: 2.1003e-23, cp: 0), // PDG M253W/2026; hbar / total width
    Hadron(name: "D1(2420)-", mass: 2423.4, spin: 1.0, isospin: 0.5, quarks: ["c", "d"], state: 2, charge: -1.0, constituentTypes: [1,0], isospin3: -0.5, decayTime: 2.1003e-23, cp: 0), // PDG M253W/2026; hbar / total width
    Hadron(name: "D1(2430)0", mass: 2412.0, spin: 1.0, isospin: 0.5, quarks: ["c", "u"], state: 2, charge: 0.0, constituentTypes: [0,1], asymmetry: 1.0, isospin3: -0.5, decayTime: 2.09567e-24, cp: 0), // PDG M180W/2026; hbar / total width
    Hadron(name: "D1(2430)0bar", mass: 2412.0, spin: 1.0, isospin: 0.5, quarks: ["c", "u"], state: 2, charge: 0.0, constituentTypes: [1,0], asymmetry: 1.0, isospin3: 0.5, decayTime: 2.09567e-24, cp: 0), // PDG M180W/2026; hbar / total width
    Hadron(name: "D2*(2460)0", mass: 2462.6, spin: 2.0, isospin: 0.5, quarks: ["c", "u"], state: 2, charge: 0.0, constituentTypes: [0,1], isospin3: -0.5, decayTime: 1.39165e-23, cp: 0), // PDG M254W/2026; hbar / total width
    Hadron(name: "D2*(2460)0bar", mass: 2462.6, spin: 2.0, isospin: 0.5, quarks: ["c", "u"], state: 2, charge: 0.0, constituentTypes: [1,0], isospin3: 0.5, decayTime: 1.39165e-23, cp: 0), // PDG M254W/2026; hbar / total width
    Hadron(name: "D2*(2460)+", mass: 2465.4, spin: 2.0, isospin: 0.5, quarks: ["c", "d"], state: 2, charge: 1.0, constituentTypes: [0,1], isospin3: 0.5, decayTime: 1.39165e-23, cp: 0), // PDG M254W/2026; hbar / total width
    Hadron(name: "D2*(2460)-", mass: 2465.4, spin: 2.0, isospin: 0.5, quarks: ["c", "d"], state: 2, charge: -1.0, constituentTypes: [1,0], isospin3: -0.5, decayTime: 1.39165e-23, cp: 0), // PDG M254W/2026; hbar / total width
    Hadron(name: "Ds1(2460)+", mass: 2459.5, spin: 1.0, isospin: 0.0, quarks: ["c", "s"], state: 2, charge: 1.0, constituentTypes: [0,1], isospin3: 0.0, decayTime: .nan, cp: 0), // PDG M173W/2026: lifetime > 1.88061e-22 s (limit only)
    Hadron(name: "Ds1(2460)-", mass: 2459.5, spin: 1.0, isospin: 0.0, quarks: ["c", "s"], state: 2, charge: -1.0, constituentTypes: [1,0], isospin3: 0.0, decayTime: .nan, cp: 0), // PDG M173W/2026: lifetime > 1.88061e-22 s (limit only)
    Hadron(name: "Ds1(2536)+", mass: 2535.12, spin: 1.0, isospin: 0.0, quarks: ["c", "s"], state: 2, orbital: 1, charge: 1.0, constituentTypes: [0,1], isospin3: 0.0, decayTime: 7.14607e-22, cp: 0), // PDG M121W/2026; hbar / total width
    Hadron(name: "Ds1(2536)-", mass: 2535.12, spin: 1.0, isospin: 0.0, quarks: ["c", "s"], state: 2, orbital: 1, charge: -1.0, constituentTypes: [1,0], isospin3: 0.0, decayTime: 7.14607e-22, cp: 0), // PDG M121W/2026; hbar / total width
    Hadron(name: "Ds2*(2573)+", mass: 2569.1, spin: 2.0, isospin: 0.0, quarks: ["c", "s"], state: 2, charge: 1.0, constituentTypes: [0,1], isospin3: 0.0, decayTime: 3.89241e-23, cp: 0), // PDG M148W/2026; hbar / total width
    Hadron(name: "Ds2*(2573)-", mass: 2569.1, spin: 2.0, isospin: 0.0, quarks: ["c", "s"], state: 2, charge: -1.0, constituentTypes: [1,0], isospin3: 0.0, decayTime: 3.89241e-23, cp: 0), // PDG M148W/2026; hbar / total width
    Hadron(name: "Ds0(2590)+", mass: 2591.0, spin: 0.0, isospin: 0.0, quarks: ["c", "s"], state: 3, charge: 1.0, constituentTypes: [0,1], isospin3: 0.0, decayTime: 7.39564e-24, cp: 0), // PDG M256W/2026; hbar / total width
    Hadron(name: "Ds0(2590)-", mass: 2591.0, spin: 0.0, isospin: 0.0, quarks: ["c", "s"], state: 3, charge: -1.0, constituentTypes: [1,0], isospin3: 0.0, decayTime: 7.39564e-24, cp: 0), // PDG M256W/2026; hbar / total width
    Hadron(name: "D*(2600)0", mass: 2627.0, spin: 1.0, isospin: 0.5, quarks: ["c", "u"], state: 3, charge: 0.0, constituentTypes: [0,1], isospin3: -0.5, decayTime: 4.67424e-24, cp: 0), // PDG M199W/2026; hbar / total width
    Hadron(name: "D*(2600)0bar", mass: 2627.0, spin: 1.0, isospin: 0.5, quarks: ["c", "u"], state: 3, charge: 0.0, constituentTypes: [1,0], isospin3: 0.5, decayTime: 4.67424e-24, cp: 0), // PDG M199W/2026; hbar / total width
    Hadron(name: "D*(2600)+", mass: 2621.3, spin: 1.0, isospin: 0.5, quarks: ["c", "d"], state: 3, charge: 1.0, constituentTypes: [0,1], isospin3: 0.5, decayTime: 4.67424e-24, cp: 0), // PDG M199W/2026; hbar / total width
    Hadron(name: "D*(2600)-", mass: 2621.3, spin: 1.0, isospin: 0.5, quarks: ["c", "d"], state: 3, charge: -1.0, constituentTypes: [1,0], isospin3: -0.5, decayTime: 4.67424e-24, cp: 0), // PDG M199W/2026; hbar / total width
    Hadron(name: "Ds1*(2700)+", mass: 2714.0, spin: 1.0, isospin: 0.0, quarks: ["c", "s"], state: 3, charge: 1.0, constituentTypes: [0,1], isospin3: 0.0, decayTime: 5.40122e-24, cp: 0), // PDG M182W/2026; hbar / total width
    Hadron(name: "Ds1*(2700)-", mass: 2714.0, spin: 1.0, isospin: 0.0, quarks: ["c", "s"], state: 3, charge: -1.0, constituentTypes: [1,0], isospin3: 0.0, decayTime: 5.40122e-24, cp: 0), // PDG M182W/2026; hbar / total width
    Hadron(name: "D*(2750)0", mass: 2763.1, spin: 3.0, isospin: 0.5, quarks: ["c", "u"], state: 4, charge: 0.0, constituentTypes: [0,1], isospin3: -0.5, decayTime: 9.97054e-24, cp: 0), // PDG M203W/2026; hbar / total width
    Hadron(name: "D*(2750)0bar", mass: 2763.1, spin: 3.0, isospin: 0.5, quarks: ["c", "u"], state: 4, charge: 0.0, constituentTypes: [1,0], isospin3: 0.5, decayTime: 9.97054e-24, cp: 0), // PDG M203W/2026; hbar / total width
    Hadron(name: "Ds1*(2860)+", mass: 2859.0, spin: 1.0, isospin: 0.0, quarks: ["c", "s"], state: 4, charge: 1.0, constituentTypes: [0,1], isospin3: 0.0, decayTime: 4.1397e-24, cp: 0), // PDG M196W/2026; hbar / total width
    Hadron(name: "Ds1*(2860)-", mass: 2859.0, spin: 1.0, isospin: 0.0, quarks: ["c", "s"], state: 4, charge: -1.0, constituentTypes: [1,0], isospin3: 0.0, decayTime: 4.1397e-24, cp: 0), // PDG M196W/2026; hbar / total width
    Hadron(name: "Ds3*(2860)+", mass: 2860.0, spin: 3.0, isospin: 0.0, quarks: ["c", "s"], state: 4, charge: 1.0, constituentTypes: [0,1], isospin3: 0.0, decayTime: 1.24191e-23, cp: 0), // PDG M226W/2026; hbar / total width
    Hadron(name: "Ds3*(2860)-", mass: 2860.0, spin: 3.0, isospin: 0.0, quarks: ["c", "s"], state: 4, charge: -1.0, constituentTypes: [1,0], isospin3: 0.0, decayTime: 1.24191e-23, cp: 0), // PDG M226W/2026; hbar / total width
    Hadron(name: "Eta_c(1S)", mass: 2984.09, spin: 0.0, isospin: 0.0, quarks: ["c", "c"], state: 1, charge: 0.0, constituentTypes: [0,1], isospin3: 0.0, decayTime: 2.19541e-23, cp: 0), // PDG M026W/2026; hbar / total width
    Hadron(name: "DsJ(3040)+", mass: 3044.0, spin: 1.0, isospin: 0.0, quarks: ["c", "s"], state: 5, charge: 1.0, constituentTypes: [0,1], isospin3: 0.0, decayTime: 2.75402e-24, cp: 0), // PDG M197W/2026; hbar / total width
    Hadron(name: "DsJ(3040)-", mass: 3044.0, spin: 1.0, isospin: 0.0, quarks: ["c", "s"], state: 5, charge: -1.0, constituentTypes: [1,0], isospin3: 0.0, decayTime: 2.75402e-24, cp: 0), // PDG M197W/2026; hbar / total width
    Hadron(name: "J/Psi", mass: 3096.9, spin: 1.0, isospin: 0.0, quarks: ["c", "c"], state: 1, charge: 0.0, constituentTypes: [0,1], isospin3: 0.0, decayTime: 7.2e-21, cp: 0), 
    Hadron(name: "Chi_c0(1P)", mass: 3415.5, spin: 0.0, isospin: 0.0, quarks: ["c", "c"], state: 1, orbital: 1, charge: 0.0, constituentTypes: [0,1], isospin3: 0.0, decayTime: 5.30603e-23, cp: 0), // PDG M056W/2026; hbar / total width
    Hadron(name: "Chi_c1(1P)", mass: 3510.67, spin: 1.0, isospin: 0.0, quarks: ["c", "c"], state: 1, orbital: 1, charge: 0.0, constituentTypes: [0,1], isospin3: 0.0, decayTime: 8.02784e-22, cp: 0), // PDG M055W/2026; hbar / total width
    Hadron(name: "h_c(1P)", mass: 3525.37, spin: 1.0, isospin: 0.0, quarks: ["c", "c"], state: 1, orbital: 1, charge: 0.0, constituentTypes: [0,1], asymmetry: 1.0, isospin3: 0.0, decayTime: 8.43861e-22, cp: 0), // PDG M144W/2026; hbar / total width
    Hadron(name: "Chi_c2(1P)", mass: 3556.17, spin: 2.0, isospin: 0.0, quarks: ["c", "c"], state: 1, orbital: 1, charge: 0.0, constituentTypes: [0,1], isospin3: 0.0, decayTime: 3.39294e-22, cp: 0), // PDG M057W/2026; hbar / total width
    Hadron(name: "Eta_c(2S)", mass: 3637.8, spin: 0.0, isospin: 0.0, quarks: ["c", "c"], state: 2, charge: 0.0, constituentTypes: [0,1], isospin3: 0.0, decayTime: 5.66199e-23, cp: 0), // PDG M059W/2026; hbar / total width
    Hadron(name: "Psi(2S)", mass: 3686.097, spin: 1.0, isospin: 0.0, quarks: ["c", "c"], state: 2, charge: 0.0, constituentTypes: [0,1], isospin3: 0.0, decayTime: 2.24646e-21, cp: 0), // PDG M071W: hbar / 293 keV; corrected original lifetime
    Hadron(name: "Psi(3770)", mass: 3773.7, spin: 1.0, isospin: 0.0, quarks: ["c", "c"], state: 3, charge: 0.0, constituentTypes: [0,1], isospin3: 0.0, decayTime: 2.42166e-23, cp: 0), // PDG M053W/2026; hbar / total width
    Hadron(name: "Psi2(3823)", mass: 3823.51, spin: 2.0, isospin: 0.0, quarks: ["c", "c"], state: 3, charge: 0.0, constituentTypes: [0,1], isospin3: 0.0, decayTime: .nan, cp: 0), // PDG M212W/2026: lifetime > 2.2697e-22 s (limit only)
    Hadron(name: "Psi3(3842)", mass: 3842.71, spin: 3.0, isospin: 0.0, quarks: ["c", "c"], state: 3, charge: 0.0, constituentTypes: [0,1], isospin3: 0.0, decayTime: 2.35918e-22, cp: 0), // PDG M241W/2026; hbar / total width
    Hadron(name: "Psi(4040)", mass: 4040.0, spin: 1.0, isospin: 0.0, quarks: ["c", "c"], state: 4, charge: 0.0, constituentTypes: [0,1], isospin3: 0.0, decayTime: 7.78949e-24, cp: 0), // PDG M072W/2026; hbar / total width
    Hadron(name: "Psi(4160)", mass: 4191.0, spin: 1.0, isospin: 0.0, quarks: ["c", "c"], state: 5, charge: 0.0, constituentTypes: [0,1], isospin3: 0.0, decayTime: 9.49603e-24, cp: 0), // PDG M025W/2026; hbar / total width
    Hadron(name: "Psi(4415)", mass: 4415.0, spin: 1.0, isospin: 0.0, quarks: ["c", "c"], state: 6, charge: 0.0, constituentTypes: [0,1], isospin3: 0.0, decayTime: 5.99063e-24, cp: 0), // PDG M073W/2026; hbar / total width
    Hadron(name: "B+", mass: 5279.41, spin: 0.0, isospin: 0.5, quarks: ["b", "u"], state: 1, charge: 1.0, constituentTypes: [1,0], isospin3: 0.5, decayTime: 1.638e-12, cp: 0), 
    Hadron(name: "B-", mass: 5279.41, spin: 0.0, isospin: 0.5, quarks: ["b", "u"], state: 1, charge: -1.0, constituentTypes: [0,1], isospin3: -0.5, decayTime: 1.638e-12, cp: 0), 
    Hadron(name: "B0", mass: 5279.72, spin: 0.0, isospin: 0.5, quarks: ["b", "d"], state: 1, charge: 0.0, constituentTypes: [1,0], isospin3: -0.5, decayTime: 1.5053e-12, cp: 0), 
    Hadron(name: "B̄0", mass: 5279.72, spin: 0.0, isospin: 0.5, quarks: ["b", "d"], state: 1, charge: 0.0, constituentTypes: [0,1], isospin3: 0.5, decayTime: 1.5053e-12, cp: 0), 
    Hadron(name: "B*+", mass: 5324.75, spin: 1.0, isospin: 0.5, quarks: ["b", "u"], state: 1, charge: 1.0, constituentTypes: [1,0], isospin3: 0.5, decayTime: .nan, cp: 0), // PDG S085/2026: no numerical total width or lifetime
    Hadron(name: "B*-", mass: 5324.75, spin: 1.0, isospin: 0.5, quarks: ["b", "u"], state: 1, charge: -1.0, constituentTypes: [0,1], isospin3: -0.5, decayTime: .nan, cp: 0), // PDG S085/2026: no numerical total width or lifetime
    Hadron(name: "Bs0", mass: 5366.93, spin: 0.0, isospin: 0.0, quarks: ["b", "s"], state: 1, charge: 0.0, constituentTypes: [1,0], isospin3: 0.0, decayTime: 1.515e-12, cp: 0), // PDG S086T: reciprocal average width of Bs mass eigenstates; corrected original lifetime
    Hadron(name: "Bs̄0", mass: 5366.93, spin: 0.0, isospin: 0.0, quarks: ["b", "s"], state: 1, charge: 0.0, constituentTypes: [0,1], isospin3: 0.0, decayTime: 1.515e-12, cp: 0), // PDG S086T: reciprocal average width of Bs mass eigenstates; corrected original lifetime
    Hadron(name: "Bs*0", mass: 5415.40, spin: 1.0, isospin: 0.0, quarks: ["b", "s"], state: 1, charge: 0.0, constituentTypes: [1,0], isospin3: 0.0, decayTime: .nan, cp: 0), // PDG S087/2026: no numerical total width or lifetime
    Hadron(name: "Bs*0bar", mass: 5415.40, spin: 1.0, isospin: 0.0, quarks: ["b", "s"], state: 1, charge: 0.0, constituentTypes: [0,1], isospin3: 0.0, decayTime: .nan, cp: 0), // PDG S087/2026: no numerical total width or lifetime
    Hadron(name: "B1(5721)+", mass: 5726.0, spin: 1.0, isospin: 0.5, quarks: ["b", "u"], state: 2, charge: 1.0, constituentTypes: [1,0], isospin3: 0.5, decayTime: 2.1108e-23, cp: 0), // PDG M244W+/2026; hbar / total width
    Hadron(name: "B1(5721)-", mass: 5726.0, spin: 1.0, isospin: 0.5, quarks: ["b", "u"], state: 2, charge: -1.0, constituentTypes: [0,1], isospin3: -0.5, decayTime: 2.1108e-23, cp: 0), // PDG M244W+/2026; hbar / total width
    Hadron(name: "B1(5721)0", mass: 5726.1, spin: 1.0, isospin: 0.5, quarks: ["b", "d"], state: 2, charge: 0.0, constituentTypes: [1,0], isospin3: -0.5, decayTime: 2.39405e-23, cp: 0), // PDG M244W0/2026; hbar / total width
    Hadron(name: "B1(5721)0bar", mass: 5726.1, spin: 1.0, isospin: 0.5, quarks: ["b", "d"], state: 2, charge: 0.0, constituentTypes: [0,1], isospin3: 0.5, decayTime: 2.39405e-23, cp: 0), // PDG M244W0/2026; hbar / total width
    Hadron(name: "B2*(5747)+", mass: 5737.3, spin: 2.0, isospin: 0.5, quarks: ["b", "u"], state: 2, charge: 1.0, constituentTypes: [1,0], isospin3: 0.5, decayTime: 3.22206e-23, cp: 0), // PDG M245W+/2026; hbar / total width
    Hadron(name: "B2*(5747)-", mass: 5737.3, spin: 2.0, isospin: 0.5, quarks: ["b", "u"], state: 2, charge: -1.0, constituentTypes: [0,1], isospin3: -0.5, decayTime: 3.22206e-23, cp: 0), // PDG M245W+/2026; hbar / total width
    Hadron(name: "B2*(5747)0", mass: 5739.6, spin: 2.0, isospin: 0.5, quarks: ["b", "d"], state: 2, charge: 0.0, constituentTypes: [1,0], isospin3: -0.5, decayTime: 2.71735e-23, cp: 0), // PDG M245W0/2026; hbar / total width
    Hadron(name: "B2*(5747)0bar", mass: 5739.6, spin: 2.0, isospin: 0.5, quarks: ["b", "d"], state: 2, charge: 0.0, constituentTypes: [0,1], isospin3: 0.5, decayTime: 2.71735e-23, cp: 0), // PDG M245W0/2026; hbar / total width
    Hadron(name: "Bs1(5830)0", mass: 5828.73, spin: 1.0, isospin: 0.0, quarks: ["b", "s"], state: 2, charge: 0.0, constituentTypes: [1,0], isospin3: 0.0, decayTime: 1.31642e-21, cp: 0), // PDG M187W/2026; hbar / total width
    Hadron(name: "Bs1(5830)0bar", mass: 5828.73, spin: 1.0, isospin: 0.0, quarks: ["b", "s"], state: 2, charge: 0.0, constituentTypes: [0,1], isospin3: 0.0, decayTime: 1.31642e-21, cp: 0), // PDG M187W/2026; hbar / total width
    Hadron(name: "Bs2*(5840)0", mass: 5839.88, spin: 2.0, isospin: 0.0, quarks: ["b", "s"], state: 2, charge: 0.0, constituentTypes: [1,0], isospin3: 0.0, decayTime: 4.41958e-22, cp: 0), // PDG M186W/2026; hbar / total width
    Hadron(name: "Bs2*(5840)0bar", mass: 5839.88, spin: 2.0, isospin: 0.0, quarks: ["b", "s"], state: 2, charge: 0.0, constituentTypes: [0,1], isospin3: 0.0, decayTime: 4.41958e-22, cp: 0), // PDG M186W/2026; hbar / total width
    Hadron(name: "BsJ(5850)0", mass: 5853.0, spin: 1.0, isospin: 0.0, quarks: ["b", "s"], state: 3, charge: 0.0, constituentTypes: [1,0], isospin3: 0.0, decayTime: 1.40045e-23, cp: 0), // PDG M153W/2026; hbar / total width
    Hadron(name: "BsJ(5850)0bar", mass: 5853.0, spin: 1.0, isospin: 0.0, quarks: ["b", "s"], state: 3, charge: 0.0, constituentTypes: [0,1], isospin3: 0.0, decayTime: 1.40045e-23, cp: 0), // PDG M153W/2026; hbar / total width
    Hadron(name: "BJ(5840)0", mass: 5862.9, spin: 1.0, isospin: 0.5, quarks: ["b", "d"], state: 3, charge: 0.0, constituentTypes: [1,0], isospin3: -0.5, decayTime: 5.18277e-24, cp: 0), // PDG M246W0/2026; hbar / total width
    Hadron(name: "BJ(5840)0bar", mass: 5862.9, spin: 1.0, isospin: 0.5, quarks: ["b", "d"], state: 3, charge: 0.0, constituentTypes: [0,1], isospin3: 0.5, decayTime: 5.18277e-24, cp: 0), // PDG M246W0/2026; hbar / total width
    Hadron(name: "BJ(5840)+", mass: 5850.3, spin: 1.0, isospin: 0.5, quarks: ["b", "u"], state: 3, charge: 1.0, constituentTypes: [1,0], isospin3: 0.5, decayTime: 2.93845e-24, cp: 0), // PDG M246W+/2026; hbar / total width
    Hadron(name: "BJ(5840)-", mass: 5850.3, spin: 1.0, isospin: 0.5, quarks: ["b", "u"], state: 3, charge: -1.0, constituentTypes: [0,1], isospin3: -0.5, decayTime: 2.93845e-24, cp: 0), // PDG M246W+/2026; hbar / total width
    Hadron(name: "BJ(5970)+", mass: 5965.0, spin: 1.0, isospin: 0.5, quarks: ["b", "u"], state: 4, charge: 1.0, constituentTypes: [1,0], isospin3: 0.5, decayTime: 1.05414e-23, cp: 0), // PDG M248W+/2026; hbar / total width
    Hadron(name: "BJ(5970)-", mass: 5965.0, spin: 1.0, isospin: 0.5, quarks: ["b", "u"], state: 4, charge: -1.0, constituentTypes: [0,1], isospin3: -0.5, decayTime: 1.05414e-23, cp: 0), // PDG M248W+/2026; hbar / total width
    Hadron(name: "BJ(5970)0", mass: 5971.0, spin: 1.0, isospin: 0.5, quarks: ["b", "d"], state: 4, charge: 0.0, constituentTypes: [1,0], isospin3: -0.5, decayTime: 8.12638e-24, cp: 0), // PDG M248W0/2026; hbar / total width
    Hadron(name: "BJ(5970)0bar", mass: 5971.0, spin: 1.0, isospin: 0.5, quarks: ["b", "d"], state: 4, charge: 0.0, constituentTypes: [0,1], isospin3: 0.5, decayTime: 8.12638e-24, cp: 0), // PDG M248W0/2026; hbar / total width
    Hadron(name: "BsJ(6063)0", mass: 6063.5, spin: 1.0, isospin: 0.0, quarks: ["b", "s"], state: 4, charge: 0.0, constituentTypes: [1,0], isospin3: 0.0, decayTime: 2.53158e-23, cp: 0), // PDG M257W/2026; hbar / total width
    Hadron(name: "BsJ(6063)0bar", mass: 6063.5, spin: 1.0, isospin: 0.0, quarks: ["b", "s"], state: 4, charge: 0.0, constituentTypes: [0,1], isospin3: 0.0, decayTime: 2.53158e-23, cp: 0), // PDG M257W/2026; hbar / total width
    Hadron(name: "BsJ(6114)0", mass: 6114.0, spin: 2.0, isospin: 0.0, quarks: ["b", "s"], state: 4, charge: 0.0, constituentTypes: [1,0], isospin3: 0.0, decayTime: 9.97291e-24, cp: 0), // PDG M258W/2026; hbar / total width
    Hadron(name: "BsJ(6114)0bar", mass: 6114.0, spin: 2.0, isospin: 0.0, quarks: ["b", "s"], state: 4, charge: 0.0, constituentTypes: [0,1], isospin3: 0.0, decayTime: 9.97291e-24, cp: 0), // PDG M258W/2026; hbar / total width
    Hadron(name: "Bc+", mass: 6273.47, spin: 0.0, isospin: 0.0, quarks: ["b", "c"], state: 1, charge: 1.0, constituentTypes: [1,0], isospin3: 0.0, decayTime: 5.094e-13, cp: 0), 
    Hadron(name: "Bc-", mass: 6273.47, spin: 0.0, isospin: 0.0, quarks: ["b", "c"], state: 1, charge: -1.0, constituentTypes: [0,1], isospin3: 0.0, decayTime: 5.094e-13, cp: 0), 
    Hadron(name: "Bc(2S)*+", mass: 6906.0, spin: 1.0, isospin: 0.0, quarks: ["b", "c"], state: 2, charge: 1.0, constituentTypes: [1,0], isospin3: 0.0, decayTime: .nan, cp: 0), // PDG M217/2026: no numerical total width or lifetime
    Hadron(name: "Bc(2S)*-", mass: 6906.0, spin: 1.0, isospin: 0.0, quarks: ["b", "c"], state: 2, charge: -1.0, constituentTypes: [0,1], isospin3: 0.0, decayTime: .nan, cp: 0), // PDG M217/2026: no numerical total width or lifetime
    Hadron(name: "Eta_b(1S)", mass: 9398.7, spin: 0.0, isospin: 0.0, quarks: ["b", "b"], state: 1, charge: 0.0, constituentTypes: [0,1], isospin3: 0.0, decayTime: 6.5891e-23, cp: 0), // PDG M171W/2026; hbar / total width
    Hadron(name: "Upsilon(1S)", mass: 9460.4, spin: 1.0, isospin: 0.0, quarks: ["b", "b"], state: 1, charge: 0.0, constituentTypes: [0,1], isospin3: 0.0, decayTime: 1.21e-20, cp: 0), 
    Hadron(name: "Chi_b0(1P)", mass: 9859.44, spin: 0.0, isospin: 0.0, quarks: ["b", "b"], state: 1, orbital: 1, charge: 0.0, constituentTypes: [0,1], isospin3: 0.0, decayTime: .nan, cp: 0), // PDG M076/2026: no numerical total width or lifetime
    Hadron(name: "Chi_b1(1P)", mass: 9892.78, spin: 1.0, isospin: 0.0, quarks: ["b", "b"], state: 1, orbital: 1, charge: 0.0, constituentTypes: [0,1], isospin3: 0.0, decayTime: .nan, cp: 0), // PDG M077/2026: no numerical total width or lifetime
    Hadron(name: "h_b(1P)", mass: 9899.3, spin: 1.0, isospin: 0.0, quarks: ["b", "b"], state: 1, orbital: 1, charge: 0.0, constituentTypes: [0,1], asymmetry: 1.0, isospin3: 0.0, decayTime: .nan, cp: 0), // PDG M204/2026: no numerical total width or lifetime
    Hadron(name: "Chi_b2(1P)", mass: 9912.21, spin: 2.0, isospin: 0.0, quarks: ["b", "b"], state: 1, orbital: 1, charge: 0.0, constituentTypes: [0,1], isospin3: 0.0, decayTime: .nan, cp: 0), // PDG M078/2026: no numerical total width or lifetime
    Hadron(name: "Eta_b(2S)", mass: 9999.0, spin: 0.0, isospin: 0.0, quarks: ["b", "b"], state: 2, charge: 0.0, constituentTypes: [0,1], isospin3: 0.0, decayTime: .nan, cp: 0), // PDG M200W/2026: lifetime > 2.74255e-23 s (limit only)
    Hadron(name: "Upsilon(2S)", mass: 10023.4, spin: 1.0, isospin: 0.0, quarks: ["b", "b"], state: 2, charge: 0.0, constituentTypes: [0,1], isospin3: 0.0, decayTime: 2.05820e-20, cp: 0), // PDG M052W: hbar / 31.98 keV; corrected original lifetime
    Hadron(name: "Chi_b0(2P)", mass: 10232.5, spin: 0.0, isospin: 0.0, quarks: ["b", "b"], state: 2, orbital: 1, charge: 0.0, constituentTypes: [0,1], isospin3: 0.0, decayTime: .nan, cp: 0), // PDG M079/2026: no numerical total width or lifetime
    Hadron(name: "Chi_b1(2P)", mass: 10255.46, spin: 1.0, isospin: 0.0, quarks: ["b", "b"], state: 2, orbital: 1, charge: 0.0, constituentTypes: [0,1], isospin3: 0.0, decayTime: .nan, cp: 0), // PDG M080/2026: no numerical total width or lifetime
    Hadron(name: "h_b(2P)", mass: 10259.8, spin: 1.0, isospin: 0.0, quarks: ["b", "b"], state: 2, orbital: 1, charge: 0.0, constituentTypes: [0,1], asymmetry: 1.0, isospin3: 0.0, decayTime: .nan, cp: 0), // PDG M205/2026: no numerical total width or lifetime
    Hadron(name: "Chi_b2(2P)", mass: 10268.65, spin: 2.0, isospin: 0.0, quarks: ["b", "b"], state: 2, orbital: 1, charge: 0.0, constituentTypes: [0,1], isospin3: 0.0, decayTime: .nan, cp: 0), // PDG M081/2026: no numerical total width or lifetime
    Hadron(name: "Upsilon(3S)", mass: 10355.1, spin: 1.0, isospin: 0.0, quarks: ["b", "b"], state: 3, charge: 0.0, constituentTypes: [0,1], isospin3: 0.0, decayTime: 3.23923e-20, cp: 0), // PDG M048W: hbar / 20.32 keV; corrected original lifetime
    Hadron(name: "Chi_b1(3P)", mass: 10513.4, spin: 1.0, isospin: 0.0, quarks: ["b", "b"], state: 3, orbital: 1, charge: 0.0, constituentTypes: [0,1], isospin3: 0.0, decayTime: .nan, cp: 0), // PDG M206/2026: no numerical total width or lifetime
    Hadron(name: "Chi_b2(3P)", mass: 10524.0, spin: 2.0, isospin: 0.0, quarks: ["b", "b"], state: 3, orbital: 1, charge: 0.0, constituentTypes: [0,1], isospin3: 0.0, decayTime: .nan, cp: 0), // PDG M238/2026: no numerical total width or lifetime
    Hadron(name: "Upsilon(4S)", mass: 10579.4, spin: 1.0, isospin: 0.0, quarks: ["b", "b"], state: 4, charge: 0.0, constituentTypes: [0,1], isospin3: 0.0, decayTime: 3.21079e-23, cp: 0), // PDG M047W: hbar / 20.5 MeV; corrected original lifetime
    Hadron(name: "Upsilon(5S)", mass: 10885.2, spin: 1.0, isospin: 0.0, quarks: ["b", "b"], state: 5, charge: 0.0, constituentTypes: [0,1], isospin3: 0.0, decayTime: 1.77895e-23, cp: 0), // PDG M092W: hbar / 37 MeV; corrected original lifetime
    Hadron(name: "Upsilon(6S)", mass: 11000.0, spin: 1.0, isospin: 0.0, quarks: ["b", "b"], state: 6, charge: 0.0, constituentTypes: [0,1], isospin3: 0.0, decayTime: 2.71913e-23, cp: 0), // PDG M093W/2026; hbar / total width
    Hadron(name: "K*(1410)+", mass: 1414.0, spin: 1.0, isospin: 0.5, quarks: ["u", "s"], state: 2,  orbital: 0, charge: 1.0, constituentTypes: [0,1], isospin3: 0.5, decayTime: 2.83948e-24, cp: 0), // PDG M094W/2026; hbar / total width
    Hadron(name: "K*(1410)-", mass: 1414.0, spin: 1.0, isospin: 0.5, quarks: ["u", "s"], state: 2,  orbital: 0, charge: -1.0, constituentTypes: [1,0], isospin3: -0.5, decayTime: 2.83948e-24, cp: 0), // PDG M094W/2026; hbar / total width
    Hadron(name: "K*(1410)0", mass: 1414.0, spin: 1.0, isospin: 0.5, quarks: ["d", "s"], state: 2,  orbital: 0, charge: 0.0, constituentTypes: [0,1], isospin3: -0.5, decayTime: 2.83948e-24, cp: 0), // PDG M094W/2026; hbar / total width
    Hadron(name: "K*(1410)0bar", mass: 1414.0, spin: 1.0, isospin: 0.5, quarks: ["d", "s"], state: 2,  orbital: 0, charge: 0.0, constituentTypes: [1,0], isospin3: 0.5, decayTime: 2.83948e-24, cp: 0), // PDG M094W/2026; hbar / total width
    Hadron(name: "K0*(1430)+", mass: 1425.0, spin: 0.0, isospin: 0.5, quarks: ["u", "s"], state: 2,  orbital: 1, charge: 1.0, constituentTypes: [0,1], isospin3: 0.5, decayTime: 2.43782e-24, cp: 0), // PDG M019W/2026; hbar / total width
    Hadron(name: "K0*(1430)-", mass: 1425.0, spin: 0.0, isospin: 0.5, quarks: ["u", "s"], state: 2,  orbital: 1, charge: -1.0, constituentTypes: [1,0], isospin3: -0.5, decayTime: 2.43782e-24, cp: 0), // PDG M019W/2026; hbar / total width
    Hadron(name: "K0*(1430)0", mass: 1425.0, spin: 0.0, isospin: 0.5, quarks: ["d", "s"], state: 2,  orbital: 1, charge: 0.0, constituentTypes: [0,1], isospin3: -0.5, decayTime: 2.43782e-24, cp: 0), // PDG M019W/2026; hbar / total width
    Hadron(name: "K0*(1430)0bar", mass: 1425.0, spin: 0.0, isospin: 0.5, quarks: ["d", "s"], state: 2,  orbital: 1, charge: 0.0, constituentTypes: [1,0], isospin3: 0.5, decayTime: 2.43782e-24, cp: 0), // PDG M019W/2026; hbar / total width
    Hadron(name: "K2*(1430)+", mass: 1427.3, spin: 2.0, isospin: 0.5, quarks: ["u", "s"], state: 2,  orbital: 1, charge: 1.0, constituentTypes: [0,1], isospin3: 0.5, decayTime: 6.57974e-24, cp: 0), // PDG M022W1/2026; hbar / total width
    Hadron(name: "K2*(1430)-", mass: 1427.3, spin: 2.0, isospin: 0.5, quarks: ["u", "s"], state: 2,  orbital: 1, charge: -1.0, constituentTypes: [1,0], isospin3: -0.5, decayTime: 6.57974e-24, cp: 0), // PDG M022W1/2026; hbar / total width
    Hadron(name: "K2*(1430)0", mass: 1432.4, spin: 2.0, isospin: 0.5, quarks: ["d", "s"], state: 2,  orbital: 1, charge: 0.0, constituentTypes: [0,1], isospin3: -0.5, decayTime: 6.04215e-24, cp: 0), // PDG M022W4/2026; hbar / total width
    Hadron(name: "K2*(1430)0bar", mass: 1432.4, spin: 2.0, isospin: 0.5, quarks: ["d", "s"], state: 2,  orbital: 1, charge: 0.0, constituentTypes: [1,0], isospin3: 0.5, decayTime: 6.04215e-24, cp: 0), // PDG M022W4/2026; hbar / total width
    Hadron(name: "K*(1680)+", mass: 1718.0, spin: 1.0, isospin: 0.5, quarks: ["u", "s"], state: 3,  orbital: 2, charge: 1.0, constituentTypes: [0,1], isospin3: 0.5, decayTime: 2.04146e-24, cp: 0), // PDG M095W/2026; hbar / total width
    Hadron(name: "K*(1680)-", mass: 1718.0, spin: 1.0, isospin: 0.5, quarks: ["u", "s"], state: 3,  orbital: 2, charge: -1.0, constituentTypes: [1,0], isospin3: -0.5, decayTime: 2.04146e-24, cp: 0), // PDG M095W/2026; hbar / total width
    Hadron(name: "K*(1680)0", mass: 1718.0, spin: 1.0, isospin: 0.5, quarks: ["d", "s"], state: 3,  orbital: 2, charge: 0.0, constituentTypes: [0,1], isospin3: -0.5, decayTime: 2.04146e-24, cp: 0), // PDG M095W/2026; hbar / total width
    Hadron(name: "K*(1680)0bar", mass: 1718.0, spin: 1.0, isospin: 0.5, quarks: ["d", "s"], state: 3,  orbital: 2, charge: 0.0, constituentTypes: [1,0], isospin3: 0.5, decayTime: 2.04146e-24, cp: 0), // PDG M095W/2026; hbar / total width
    Hadron(name: "K3*(1780)+", mass: 1779.0, spin: 3.0, isospin: 0.5, quarks: ["u", "s"], state: 3,  orbital: 2, charge: 1.0, constituentTypes: [0,1], isospin3: 0.5, decayTime: 4.0824e-24, cp: 0), // PDG M060W/2026; hbar / total width
    Hadron(name: "K3*(1780)-", mass: 1779.0, spin: 3.0, isospin: 0.5, quarks: ["u", "s"], state: 3,  orbital: 2, charge: -1.0, constituentTypes: [1,0], isospin3: -0.5, decayTime: 4.0824e-24, cp: 0), // PDG M060W/2026; hbar / total width
    Hadron(name: "K3*(1780)0", mass: 1779.0, spin: 3.0, isospin: 0.5, quarks: ["d", "s"], state: 3,  orbital: 2, charge: 0.0, constituentTypes: [0,1], isospin3: -0.5, decayTime: 4.0824e-24, cp: 0), // PDG M060W/2026; hbar / total width
    Hadron(name: "K3*(1780)0bar", mass: 1779.0, spin: 3.0, isospin: 0.5, quarks: ["d", "s"], state: 3,  orbital: 2, charge: 0.0, constituentTypes: [1,0], isospin3: 0.5, decayTime: 4.0824e-24, cp: 0), // PDG M060W/2026; hbar / total width
    Hadron(name: "K4*(2045)+", mass: 2048.0, spin: 4.0, isospin: 0.5, quarks: ["u", "s"], state: 4,  orbital: 3, charge: 1.0, constituentTypes: [0,1], isospin3: 0.5, decayTime: 3.30157e-24, cp: 0), // PDG M035W/2026; hbar / total width
    Hadron(name: "K4*(2045)-", mass: 2048.0, spin: 4.0, isospin: 0.5, quarks: ["u", "s"], state: 4,  orbital: 3, charge: -1.0, constituentTypes: [1,0], isospin3: -0.5, decayTime: 3.30157e-24, cp: 0), // PDG M035W/2026; hbar / total width
    Hadron(name: "K4*(2045)0", mass: 2048.0, spin: 4.0, isospin: 0.5, quarks: ["d", "s"], state: 4,  orbital: 3, charge: 0.0, constituentTypes: [0,1], isospin3: -0.5, decayTime: 3.30157e-24, cp: 0), // PDG M035W/2026; hbar / total width
    Hadron(name: "K4*(2045)0bar", mass: 2048.0, spin: 4.0, isospin: 0.5, quarks: ["d", "s"], state: 4,  orbital: 3, charge: 0.0, constituentTypes: [1,0], isospin3: 0.5, decayTime: 3.30157e-24, cp: 0), // PDG M035W/2026; hbar / total width
    Hadron(name: "Pi2(1670)+", mass: 1670.6, spin: 2.0, isospin: 1.0, quarks: ["u", "d"], state: 3,  orbital: 2, charge: 1.0, constituentTypes: [0,1], isospin3: 1.0, decayTime: 2.55586e-24, cp: 0), // PDG M034W/2026; hbar / total width
    Hadron(name: "Pi2(1670)-", mass: 1670.6, spin: 2.0, isospin: 1.0, quarks: ["u", "d"], state: 3,  orbital: 2, charge: -1.0, constituentTypes: [1,0], isospin3: -1.0, decayTime: 2.55586e-24, cp: 0), // PDG M034W/2026; hbar / total width
    Hadron(name: "a2(1700)+", mass: 1706.0, spin: 2.0, isospin: 1.0, quarks: ["u", "d"], state: 3,  orbital: 1, charge: 1.0, constituentTypes: [0,1], isospin3: 1.0, decayTime: 1.74095e-24, cp: 0), // PDG M162W/2026; hbar / total width
    Hadron(name: "a2(1700)-", mass: 1706.0, spin: 2.0, isospin: 1.0, quarks: ["u", "d"], state: 3,  orbital: 1, charge: -1.0, constituentTypes: [1,0], isospin3: -1.0, decayTime: 1.74095e-24, cp: 0), // PDG M162W/2026; hbar / total width
    Hadron(name: "D1*(2760)0", mass: 2781.0, spin: 1.0, isospin: 0.5, quarks: ["c", "u"], state: 3,  orbital: 2, charge: 0.0, constituentTypes: [0,1], isospin3: -0.5, decayTime: 3.71871e-24, cp: 0), // PDG M249W/2026; hbar / total width
    Hadron(name: "D1*(2760)0bar", mass: 2781.0, spin: 1.0, isospin: 0.5, quarks: ["c", "u"], state: 3,  orbital: 2, charge: 0.0, constituentTypes: [1,0], isospin3: 0.5, decayTime: 3.71871e-24, cp: 0), // PDG M249W/2026; hbar / total width
    Hadron(name: "D2*(3000)0", mass: 3214.0, spin: 2.0, isospin: 0.5, quarks: ["c", "u"], state: 3,  orbital: 1, charge: 0.0, constituentTypes: [0,1], isospin3: -0.5, decayTime: 3.53877e-24, cp: 0), // PDG M229W/2026; hbar / total width
    Hadron(name: "D2*(3000)0bar", mass: 3214.0, spin: 2.0, isospin: 0.5, quarks: ["c", "u"], state: 3,  orbital: 1, charge: 0.0, constituentTypes: [1,0], isospin3: 0.5, decayTime: 3.53877e-24, cp: 0), // PDG M229W/2026; hbar / total width
    Hadron(name: "Upsilon2(1D)", mass: 10163.7, spin: 2.0, isospin: 0.0, quarks: ["b", "b"], state: 3,  orbital: 2, charge: 0.0, constituentTypes: [0,1], isospin3: 0.0, decayTime: .nan, cp: 0), // PDG M177/2026: no numerical total width or lifetime

    // Baryons
    Hadron(name: "Proton", mass: 938.27208943, spin: 0.5, isospin: 0.5, quarks: ["u", "u", "d"], state: 1, charge: 1.0, constituentTypes: [0,0,0], isospin3: 0.5, decayTime: 0.0, cp: 0), 
    Hadron(name: "Neutron", mass: 939.5654219, spin: 0.5, isospin: 0.5, quarks: ["u", "d", "d"], state: 1, charge: 0.0, constituentTypes: [0,0,0], isospin3: -0.5, decayTime: 880, cp: 0), 
    Hadron(name: "Lambda0", mass: 1115.683, spin: 0.5, isospin: 0.0, quarks: ["u", "d", "s"], state: 1, charge: 0.0, constituentTypes: [0,0,0], isospin3: 0, decayTime: 2.631e-10, cp: 0), 
    Hadron(name: "Sigma+", mass: 1189.370, spin: 0.5, isospin: 1.0, quarks: ["u", "u", "s"], state: 1, charge: 1.0, constituentTypes: [0,0,0], isospin3: 1, decayTime: 8.0e-11, cp: 0), 
    Hadron(name: "Sigma0", mass: 1192.642, spin: 0.5, isospin: 1.0, quarks: ["u", "d", "s"], state: 1, charge: 0.0, constituentTypes: [0,0,0], isospin3: 0, decayTime: 7.4e-20, cp: 0), // PDG 2026 baryons summary p. 29, mean life; corrected original lifetime
    Hadron(name: "Sigma−", mass: 1197.449, spin: 0.5, isospin: 1.0, quarks: ["d", "d", "s"], state: 1, charge: -1.0, constituentTypes: [0,0,0], isospin3: -1, decayTime: 1.5e-10, cp: 0), 
    Hadron(name: "Delta++", mass: 1232.000, spin: 1.5, isospin: 1.5, quarks: ["u", "u", "u"], state: 1, charge: 2.0, constituentTypes: [0,0,0], isospin3: 3/2, decayTime: 5.62574e-24, cp: 0), // PDG 2026 baryons summary p. 17, hbar / representative BW width 117 MeV; corrected original lifetime
    Hadron(name: "Delta+", mass: 1232.000, spin: 1.5, isospin: 1.5, quarks: ["u", "u", "d"], state: 1, charge: 1.0, constituentTypes: [0,0,0], isospin3: 1/2, decayTime: 5.62574e-24, cp: 0), // PDG 2026 baryons summary p. 17, hbar / representative BW width 117 MeV; corrected original lifetime
    Hadron(name: "Delta0", mass: 1232.000, spin: 1.5, isospin: 1.5, quarks: ["u", "d", "d"], state: 1, charge: 0.0, constituentTypes: [0,0,0], isospin3: -1/2, decayTime: 5.62574e-24, cp: 0), // PDG 2026 baryons summary p. 17, hbar / representative BW width 117 MeV; corrected original lifetime
    Hadron(name: "Delta−", mass: 1232.000, spin: 1.5, isospin: 1.5, quarks: ["d", "d", "d"], state: 1, charge: -1.0, constituentTypes: [0,0,0], isospin3: -3/2, decayTime: 5.62574e-24, cp: 0), // PDG 2026 baryons summary p. 17, hbar / representative BW width 117 MeV; corrected original lifetime
    Hadron(name: "Xi0", mass: 1314.860, spin: 0.5, isospin: 0.5, quarks: ["u", "s", "s"], state: 1, charge: 0.0, constituentTypes: [0,0,0], isospin3: 0.5, decayTime: 2.9e-10, cp: 0), 
    Hadron(name: "Xi−", mass: 1321.710, spin: 0.5, isospin: 0.5, quarks: ["d", "s", "s"], state: 1, charge: -1.0, constituentTypes: [0,0,0], isospin3: -0.5, decayTime: 1.64e-10, cp: 0), 
    Hadron(name: "Sigma*+", mass: 1382.83, spin: 1.5, isospin: 1.0, quarks: ["u", "u", "s"], state: 1, charge: 1.0, constituentTypes: [0,0,0], isospin3: 1.0, decayTime: 1.82067e-23, cp: 0), // PDG B043W+/2026; hbar / total width
    Hadron(name: "Sigma*0", mass: 1383.8, spin: 1.5, isospin: 1.0, quarks: ["u", "d", "s"], state: 1, charge: 0.0, constituentTypes: [0,0,0], isospin3: 0.0, decayTime: 1.51021e-23, cp: 0), // PDG B043W0/2026; hbar / total width
    Hadron(name: "Sigma*-", mass: 1387.2, spin: 1.5, isospin: 1.0, quarks: ["d", "d", "s"], state: 1, charge: -1.0, constituentTypes: [0,0,0], isospin3: -1.0, decayTime: 1.66867e-23, cp: 0), // PDG B043W-/2026; hbar / total width
    Hadron(name: "Lambda(1405)0", mass: 1405.1, spin: 0.5, isospin: 0.0, quarks: ["u", "d", "s"], state: 2, charge: 0.0, constituentTypes: [0,0,0], isospin3: 0.0, decayTime: 1.30438e-23, cp: 0), // PDG B037W1/2026; hbar / total width
    Hadron(name: "Lambda(1520)0", mass: 1519.0, spin: 1.5, isospin: 0.0, quarks: ["u", "d", "s"], state: 2, charge: 0.0, constituentTypes: [0,0,0], isospin3: 0.0, decayTime: 4.11382e-23, cp: 0), // PDG B038W/2026; width range 15 to 16 to 17 MeV; representative lifetime from central width
    Hadron(name: "Xi*0", mass: 1531.80, spin: 1.5, isospin: 0.5, quarks: ["u", "s", "s"], state: 1, charge: 0.0, constituentTypes: [0,0,0], isospin3: 0.5, decayTime: 7.20364e-23, cp: 0), // PDG B049W0/2026; hbar / total width
    Hadron(name: "Xi*-", mass: 1535.0, spin: 1.5, isospin: 0.5, quarks: ["d", "s", "s"], state: 1, charge: -1.0, constituentTypes: [0,0,0], isospin3: -0.5, decayTime: 6.63439e-23, cp: 0), // PDG B049W-/2026; hbar / total width
    Hadron(name: "Lambda(1600)0", mass: 1600.0, spin: 0.5, isospin: 0.0, quarks: ["u", "d", "s"], state: 3, charge: 0.0, constituentTypes: [0,0,0], isospin3: 0.0, decayTime: 3.29106e-24, cp: 0), // PDG B101W/2026; width range 150 to 200 to 250 MeV; representative lifetime from central width
    Hadron(name: "Omega−", mass: 1672.450, spin: 1.5, isospin: 0.0, quarks: ["s", "s", "s"], state: 1, charge: -1.0, constituentTypes: [0,0,0], isospin3: 0, decayTime: 8.2e-11, cp: 0), 
    Hadron(name: "Lambda(1690)0", mass: 1690.0, spin: 1.5, isospin: 0.0, quarks: ["u", "d", "s"], state: 3, charge: 0.0, constituentTypes: [0,0,0], isospin3: 0.0, decayTime: 9.40303e-24, cp: 0), // PDG B055W/2026; width range 60 to 70 to 80 MeV; representative lifetime from central width
    Hadron(name: "Lambda(1820)0", mass: 1820.0, spin: 2.5, isospin: 0.0, quarks: ["u", "d", "s"], state: 4, charge: 0.0, constituentTypes: [0,0,0], isospin3: 0.0, decayTime: 8.22765e-24, cp: 0), // PDG B039W/2026; width range 70 TO 80 TO 90 MeV; representative lifetime from central width
    Hadron(name: "Xi(1690)0", mass: 1690.0, spin: 0.5, isospin: 0.5, quarks: ["u", "s", "s"], state: 2, charge: 0.0, constituentTypes: [0,0,0], isospin3: 0.5, decayTime: 3.29106e-23, cp: 0), // PDG B105W/2026; hbar / total width
    Hadron(name: "Xi(1690)-", mass: 1690.0, spin: 0.5, isospin: 0.5, quarks: ["d", "s", "s"], state: 2, charge: -1.0, constituentTypes: [0,0,0], isospin3: -0.5, decayTime: 3.29106e-23, cp: 0), // PDG B105W/2026; hbar / total width
    Hadron(name: "Xi(1820)0", mass: 1823.0, spin: 1.5, isospin: 0.5, quarks: ["u", "s", "s"], state: 3, charge: 0.0, constituentTypes: [0,0,0], isospin3: 0.5, decayTime: 2.74255e-23, cp: 0), // PDG B050W/2026; hbar / total width
    Hadron(name: "Xi(1820)-", mass: 1823.0, spin: 1.5, isospin: 0.5, quarks: ["d", "s", "s"], state: 3, charge: -1.0, constituentTypes: [0,0,0], isospin3: -0.5, decayTime: 2.74255e-23, cp: 0), // PDG B050W/2026; hbar / total width
    Hadron(name: "Xi(1950)0", mass: 1950.0, spin: 0.5, isospin: 0.5, quarks: ["u", "s", "s"], state: 4, charge: 0.0, constituentTypes: [0,0,0], isospin3: 0.5, decayTime: 1.09702e-23, cp: 0), // PDG B052W/2026; hbar / total width
    Hadron(name: "Xi(1950)-", mass: 1950.0, spin: 0.5, isospin: 0.5, quarks: ["d", "s", "s"], state: 4, charge: -1.0, constituentTypes: [0,0,0], isospin3: -0.5, decayTime: 1.09702e-23, cp: 0), // PDG B052W/2026; hbar / total width
    Hadron(name: "Omega(2012)-", mass: 2012.9, spin: 1.5, isospin: 0.0, quarks: ["s", "s", "s"], state: 2, charge: -1.0, constituentTypes: [0,0,0], isospin3: 0.0, decayTime: 1.04386e-22, cp: 0), // PDG B179W/2026; hbar / total width
    Hadron(name: "Omega(2250)-", mass: 2252.0, spin: 2.5, isospin: 0.0, quarks: ["s", "s", "s"], state: 3, charge: -1.0, constituentTypes: [0,0,0], isospin3: 0.0, decayTime: 1.19331e-23, cp: 0), // PDG B141W/2026; hbar / total width
    Hadron(name: "Lambda+c", mass: 2286.460, spin: 0.5, isospin: 0.0, quarks: ["u", "d", "c"], state: 1, charge: 1.0, constituentTypes: [0,0,0], isospin3: 0, decayTime: 2.0e-13, cp: 0), 
    Hadron(name: "Sigma++c", mass: 2453.970, spin: 0.5, isospin: 1.0, quarks: ["u", "u", "c"], state: 1, charge: 2.0, constituentTypes: [0,0,0], isospin3: 1, decayTime: 3.48260e-22, cp: 0), // PDG 2026 baryons summary p. 46, hbar / 1.89 MeV; corrected original lifetime
    Hadron(name: "Sigma+c", mass: 2452.65, spin: 0.5, isospin: 1.0, quarks: ["u", "d", "c"], state: 1, charge: 1.0, constituentTypes: [0,0,0], isospin3: 0, decayTime: 2.86179e-22, cp: 0), // PDG 2026 baryons summary p. 46, hbar / 2.3 MeV; corrected original lifetime
    Hadron(name: "Sigma0c", mass: 2453.750, spin: 0.5, isospin: 1.0, quarks: ["d", "d", "c"], state: 1, charge: 0.0, constituentTypes: [0,0,0], isospin3: -1, decayTime: 3.59679e-22, cp: 0), // PDG 2026 baryons summary p. 46, hbar / 1.83 MeV; corrected original lifetime
    Hadron(name: "Xi0c", mass: 2470.5, spin: 0.5, isospin: 0.5, quarks: ["d", "s", "c"], state: 1, charge: 0.0, constituentTypes: [0,0,0], isospin3: -0.5, decayTime: 1.500e-13, cp: 0), // PDG 2026 baryons summary p. 49, mean life; corrected original lifetime
    Hadron(name: "Xi+c", mass: 2467.79, spin: 0.5, isospin: 0.5, quarks: ["u", "s", "c"], state: 1, charge: 1.0, constituentTypes: [0,0,0], isospin3: 0.5, decayTime: 4.4e-13, cp: 0), 
    Hadron(name: "Sigma*++c", mass: 2518.41, spin: 1.5, isospin: 1.0, quarks: ["u", "u", "c"], state: 1, charge: 2.0, constituentTypes: [0,0,0], isospin3: 1.0, decayTime: 4.45395e-23, cp: 0), // PDG B115W++/2026; hbar / total width
    Hadron(name: "Sigma*+c", mass: 2517.4, spin: 1.5, isospin: 1.0, quarks: ["u", "d", "c"], state: 1, charge: 1.0, constituentTypes: [0,0,0], isospin3: 0.0, decayTime: 3.82681e-23, cp: 0), // PDG B115W+/2026; hbar / total width
    Hadron(name: "Sigma*0c", mass: 2518.48, spin: 1.5, isospin: 1.0, quarks: ["d", "d", "c"], state: 1, charge: 0.0, constituentTypes: [0,0,0], isospin3: -1.0, decayTime: 4.29613e-23, cp: 0), // PDG B115W0/2026; hbar / total width
    Hadron(name: "Xi'+c", mass: 2578.3, spin: 0.5, isospin: 0.5, quarks: ["u", "s", "c"], state: 1,  orbital: 1, charge: 1.0, constituentTypes: [0,0,0], isospin3: 0.5, decayTime: .nan, cp: 0), // PDG S058/2026: no numerical total width or lifetime
    Hadron(name: "Xi'0c", mass: 2578.8, spin: 0.5, isospin: 0.5, quarks: ["d", "s", "c"], state: 1,  orbital: 1, charge: 0.0, constituentTypes: [0,0,0], isospin3: -0.5, decayTime: .nan, cp: 0), // PDG S059/2026: no numerical total width or lifetime
    Hadron(name: "Lambda(2595)+c", mass: 2592.25, spin: 0.5, isospin: 0.0, quarks: ["u", "d", "c"], state: 2, charge: 1.0, constituentTypes: [0,0,0], isospin3: 0.0, decayTime: 2.54136e-22, cp: 0), // PDG B119W/2026; hbar / total width
    Hadron(name: "Lambda(2625)+c", mass: 2628.0, spin: 1.5, isospin: 0.0, quarks: ["u", "d", "c"], state: 2, charge: 1.0, constituentTypes: [0,0,0], isospin3: 0.0, decayTime: .nan, cp: 0), // PDG B102W/2026: lifetime > 1.26579e-21 s (limit only)
    Hadron(name: "Xi*(2645)+c", mass: 2645.17, spin: 1.5, isospin: 0.5, quarks: ["u", "s", "c"], state: 1, charge: 1.0, constituentTypes: [0,0,0], isospin3: 0.5, decayTime: 3.07854e-22, cp: 0), // PDG B146W+/2026; hbar / total width
    Hadron(name: "Xi*(2645)0c", mass: 2646.24, spin: 1.5, isospin: 0.5, quarks: ["d", "s", "c"], state: 1, charge: 0.0, constituentTypes: [0,0,0], isospin3: -0.5, decayTime: 2.8009e-22, cp: 0), // PDG B146W0/2026; hbar / total width
    Hadron(name: "Omega0c", mass: 2695.3, spin: 0.5, isospin: 0.0, quarks: ["s", "s", "c"], state: 1, charge: 0.0, constituentTypes: [0,0,0], isospin3: 0, decayTime: 2.74e-13, cp: 0), // PDG 2026 baryons summary p. 53, mean life; corrected original lifetime
    Hadron(name: "Omega*c", mass: 2766.0, spin: 1.5, isospin: 0.0, quarks: ["s", "s", "c"], state: 1, charge: 0.0, constituentTypes: [0,0,0], isospin3: 0.0, decayTime: .nan, cp: 0), // PDG S053/2026: no numerical total width or lifetime
    Hadron(name: "Xi(2790)+c", mass: 2792.0, spin: 0.5, isospin: 0.5, quarks: ["u", "s", "c"], state: 2, charge: 1.0, constituentTypes: [0,0,0], isospin3: 0.5, decayTime: 7.39564e-23, cp: 0), // PDG B149W+/2026; hbar / total width
    Hadron(name: "Xi(2790)0c", mass: 2794.0, spin: 0.5, isospin: 0.5, quarks: ["d", "s", "c"], state: 2, charge: 0.0, constituentTypes: [0,0,0], isospin3: -0.5, decayTime: 6.58212e-23, cp: 0), // PDG B149W0/2026; hbar / total width
    Hadron(name: "Sigma(2800)+c", mass: 2792.0, spin: 1.5, isospin: 1.0, quarks: ["u", "d", "c"], state: 2, charge: 1.0, constituentTypes: [0,0,0], isospin3: 0.0, decayTime: 1.06163e-23, cp: 0), // PDG B155W+/2026; hbar / total width
    Hadron(name: "Sigma(2800)++c", mass: 2801.0, spin: 1.5, isospin: 1.0, quarks: ["u", "u", "c"], state: 2, charge: 2.0, constituentTypes: [0,0,0], isospin3: 1.0, decayTime: 8.77616e-24, cp: 0), // PDG B155W++/2026; hbar / total width
    Hadron(name: "Sigma(2800)0c", mass: 2806.0, spin: 1.5, isospin: 1.0, quarks: ["d", "d", "c"], state: 2, charge: 0.0, constituentTypes: [0,0,0], isospin3: -1.0, decayTime: 9.08635e-24, cp: 0), // PDG B155W0/2026; hbar / total width
    Hadron(name: "Xi(2815)+c", mass: 2816.6, spin: 1.5, isospin: 0.5, quarks: ["u", "s", "c"], state: 2, charge: 1.0, constituentTypes: [0,0,0], isospin3: 0.5, decayTime: 3.05651e-22, cp: 0), // PDG B148W+/2026; hbar / total width
    Hadron(name: "Xi(2815)0c", mass: 2819.85, spin: 1.5, isospin: 0.5, quarks: ["d", "s", "c"], state: 2, charge: 0.0, constituentTypes: [0,0,0], isospin3: -0.5, decayTime: 2.59139e-22, cp: 0), // PDG B148W0/2026; hbar / total width
    Hadron(name: "Lambda(2860)+c", mass: 2856.1, spin: 1.5, isospin: 0.0, quarks: ["u", "d", "c"], state: 3, charge: 1.0, constituentTypes: [0,0,0], isospin3: 0.0, decayTime: 9.73686e-24, cp: 0), // PDG B178W/2026; hbar / total width
    Hadron(name: "Lambda(2880)+c", mass: 2881.63, spin: 2.5, isospin: 0.0, quarks: ["u", "d", "c"], state: 3, charge: 1.0, constituentTypes: [0,0,0], isospin3: 0.0, decayTime: 1.17721e-22, cp: 0), // PDG B151W/2026; hbar / total width
    Hadron(name: "Xi(2882)0c", mass: 2882.0, spin: 2.5, isospin: 0.5, quarks: ["d", "s", "c"], state: 2, charge: 0.0, constituentTypes: [0,0,0], isospin3: -0.5, decayTime: 5.30816e-23, cp: 0), // PDG B203W0/2026; hbar / total width
    Hadron(name: "Lambda(2910)+c", mass: 2913.8, spin: 0.5, isospin: 0.0, quarks: ["u", "d", "c"], state: 3, charge: 1.0, constituentTypes: [0,0,0], isospin3: 0.0, decayTime: 1.27068e-23, cp: 0), // PDG B206W/2026; hbar / total width
    Hadron(name: "Lambda(2940)+c", mass: 2939.6, spin: 1.5, isospin: 0.0, quarks: ["u", "d", "c"], state: 3, orbital: 1, charge: 1.0, constituentTypes: [0,0,0], isospin3: 0.0, decayTime: 3.34268e-23, cp: 0), // PDG B122W/2026; hbar / total width
    Hadron(name: "Xi(2923)+c", mass: 2923.0, spin: 0.5, isospin: 0.5, quarks: ["u", "s", "c"], state: 3, charge: 1.0, constituentTypes: [0,0,0], asymmetry: 1.0, isospin3: 0.5, decayTime: 1.24191e-22, cp: 0), // PDG B192WP/2026; hbar / total width
    Hadron(name: "Xi(2923)0c", mass: 2923.0, spin: 0.5, isospin: 0.5, quarks: ["d", "s", "c"], state: 3, charge: 0.0, constituentTypes: [0,0,0], isospin3: -0.5, decayTime: 1.13209e-22, cp: 0), // PDG B192W0/2026; hbar / total width
    Hadron(name: "Xi(2930)+c", mass: 2942.3, spin: 0.5, isospin: 0.5, quarks: ["u", "s", "c"], state: 3, charge: 1.0, constituentTypes: [0,0,0], isospin3: 0.5, decayTime: 4.44738e-23, cp: 0), // PDG B156A05/2026; hbar / total width
    Hadron(name: "Xi(2939)0c", mass: 2938.55, spin: 0.5, isospin: 0.5, quarks: ["d", "s", "c"], state: 3, charge: 0.0, constituentTypes: [0,0,0], asymmetry: 1.0, isospin3: -0.5, decayTime: 6.45306e-23, cp: 0), // PDG B156A06/2026; hbar / total width; catalogue alias of PDG Xi_c(2930)0 (mass 2938.55 MeV)
    Hadron(name: "Xi(2970)+c", mass: 2965.2, spin: 1.5, isospin: 0.5, quarks: ["u", "s", "c"], state: 3, charge: 1.0, constituentTypes: [0,0,0], isospin3: 0.5, decayTime: 2.41751e-23, cp: 0), // PDG B130W+/2026; hbar / total width
    Hadron(name: "Xi(2970)0c", mass: 2967.3, spin: 1.5, isospin: 0.5, quarks: ["d", "s", "c"], state: 3, charge: 0.0, constituentTypes: [0,0,0], isospin3: -0.5, decayTime: .nan, cp: 0), // PDG B130/2026: no numerical total width or lifetime
    Hadron(name: "Xi(3055)+c", mass: 3055.9, spin: 1.5, isospin: 0.5, quarks: ["u", "s", "c"], state: 4, charge: 1.0, constituentTypes: [0,0,0], isospin3: 0.5, decayTime: 8.25159e-23, cp: 0), // PDG B157W+/2026; hbar / total width
    Hadron(name: "Xi(3080)+c", mass: 3077.2, spin: 2.5, isospin: 0.5, quarks: ["u", "s", "c"], state: 4, charge: 1.0, constituentTypes: [0,0,0], isospin3: 0.5, decayTime: 1.71354e-22, cp: 0), // PDG B147W+/2026; hbar / total width
    Hadron(name: "Omega(3000)0c", mass: 3000.46, spin: 0.5, isospin: 0.0, quarks: ["s", "s", "c"], state: 2, charge: 0.0, constituentTypes: [0,0,0], isospin3: 0.0, decayTime: 1.71857e-22, cp: 0), // PDG B173W/2026; hbar / total width
    Hadron(name: "Omega(3050)0c", mass: 3050.17, spin: 1.5, isospin: 0.0, quarks: ["s", "s", "c"], state: 2, charge: 0.0, constituentTypes: [0,0,0], asymmetry: 1.0, isospin3: 0.0, decayTime: .nan, cp: 0), // PDG B174W/2026: lifetime > 3.65673e-22 s (limit only)
    Hadron(name: "Omega(3065)0c", mass: 3065.58, spin: 1.5, isospin: 0.0, quarks: ["s", "s", "c"], state: 2, charge: 0.0, constituentTypes: [0,0,0], isospin3: 0.0, decayTime: 1.90995e-22, cp: 0), // PDG B175W/2026; hbar / total width
    Hadron(name: "Omega(3090)0c", mass: 3090.15, spin: 0.5, isospin: 0.0, quarks: ["s", "s", "c"], state: 3, charge: 0.0, constituentTypes: [0,0,0], isospin3: 0.0, decayTime: 7.76193e-23, cp: 0), // PDG B176W/2026; hbar / total width
    Hadron(name: "Omega(3120)0c", mass: 3118.98, spin: 1.5, isospin: 0.0, quarks: ["s", "s", "c"], state: 3, charge: 0.0, constituentTypes: [0,0,0], isospin3: 0.0, decayTime: .nan, cp: 0), // PDG B177W/2026: lifetime > 2.63285e-22 s (limit only)
    Hadron(name: "Xi(3123)+c", mass: 3122.9, spin: 2.5, isospin: 0.5, quarks: ["u", "s", "c"], state: 4, charge: 1.0, constituentTypes: [0,0,0], asymmetry: 1.0, isospin3: 0.5, decayTime: 1.49594e-22, cp: 0), // PDG B158W+/2026; hbar / total width
    Hadron(name: "Omega(3185)0c", mass: 3185.0, spin: 0.5, isospin: 0.0, quarks: ["s", "s", "c"], state: 4, charge: 0.0, constituentTypes: [0,0,0], isospin3: 0.0, decayTime: 1.31642e-23, cp: 0), // PDG B209W/2026; hbar / total width
    Hadron(name: "Omega(3327)0c", mass: 3327.1, spin: 1.5, isospin: 0.0, quarks: ["s", "s", "c"], state: 5, charge: 0.0, constituentTypes: [0,0,0], isospin3: 0.0, decayTime: 3.29106e-23, cp: 0), // PDG B210W/2026; hbar / total width
    Hadron(name: "Xi++cc", mass: 3621.6, spin: 0.5, isospin: 0.5, quarks: ["u", "c", "c"], state: 1, charge: 2.0, constituentTypes: [0,0,0], isospin3: 0.5, decayTime: 2.56e-13, cp: 0), // PDG S068T/2026; mean lifetime
    Hadron(name: "Xi+cc", mass: 3619.97, spin: 0.5, isospin: 0.5, quarks: ["d", "c", "c"], state: 1, charge: 1.0, constituentTypes: [0,0,0], isospin3: -0.5, decayTime: .nan, cp: 0), // PDG S065/2026: no numerical total width or lifetime
    Hadron(name: "Omega+cc", mass: 3725.9, spin: 0.5, isospin: 0.0, quarks: ["s", "c", "c"], state: 1, charge: 1.0, constituentTypes: [0,0,0], isospin3: 0.0, decayTime: .nan, cp: 0), // No matching PDG lifetime entry
    Hadron(name: "Lambda0b", mass: 5619.57, spin: 0.5, isospin: 0.0, quarks: ["u", "d", "b"], state: 1, charge: 0.0, constituentTypes: [0,0,0], isospin3: 0, decayTime: 1.409e-12, cp: 0), 
    Hadron(name: "Xi0b", mass: 5791.7, spin: 0.5, isospin: 0.5, quarks: ["u", "s", "b"], state: 1, charge: 0.0, constituentTypes: [0,0,0], isospin3: 0.5, decayTime: 1.5e-12, cp: 0), 
    Hadron(name: "Xi−b", mass: 5797.0, spin: 0.5, isospin: 0.5, quarks: ["d", "s", "b"], state: 1, charge: -1.0, constituentTypes: [0,0,0], isospin3: -0.5, decayTime: 1.6e-12, cp: 0), 
    Hadron(name: "Sigma+b", mass: 5810.56, spin: 0.5, isospin: 1.0, quarks: ["u", "u", "b"], state: 1, charge: 1.0, constituentTypes: [0,0,0], isospin3: 1.0, decayTime: 1.32912e-22, cp: 0), // PDG S026W+/2026; hbar / total width
    Hadron(name: "Sigma-b", mass: 5815.64, spin: 0.5, isospin: 1.0, quarks: ["d", "d", "b"], state: 1, charge: -1.0, constituentTypes: [0,0,0], isospin3: -1.0, decayTime: 1.2387e-22, cp: 0), // PDG S026W-/2026; hbar / total width
    Hadron(name: "Sigma*+b", mass: 5830.32, spin: 1.5, isospin: 1.0, quarks: ["u", "u", "b"], state: 1, charge: 1.0, constituentTypes: [0,0,0], isospin3: 1.0, decayTime: 6.98511e-23, cp: 0), // PDG S062W+/2026; hbar / total width
    Hadron(name: "Sigma*-b", mass: 5834.74, spin: 1.5, isospin: 1.0, quarks: ["d", "d", "b"], state: 1, charge: -1.0, constituentTypes: [0,0,0], isospin3: -1.0, decayTime: 6.30694e-23, cp: 0), // PDG S062W-/2026; hbar / total width
    Hadron(name: "Lambda(5912)0b", mass: 5912.16, spin: 0.5, isospin: 0.0, quarks: ["u", "d", "b"], state: 2, charge: 0.0, constituentTypes: [0,0,0], isospin3: 0.0, decayTime: .nan, cp: 0), // PDG B162W/2026: lifetime > 2.63285e-21 s (limit only)
    Hadron(name: "Lambda(5920)0b", mass: 5920.07, spin: 1.5, isospin: 0.0, quarks: ["u", "d", "b"], state: 2, charge: 0.0, constituentTypes: [0,0,0], isospin3: 0.0, decayTime: .nan, cp: 0), // PDG B163W/2026: lifetime > 3.46427e-21 s (limit only)
    Hadron(name: "Xi'-b", mass: 5934.9, spin: 0.5, isospin: 0.5, quarks: ["d", "s", "b"], state: 1,  orbital: 1, charge: -1.0, constituentTypes: [0,0,0], isospin3: -0.5, decayTime: 2.19404e-20, cp: 0), // PDG B169W/2026; hbar / total width
    Hadron(name: "Xi(5945)0b", mass: 5952.3, spin: 1.5, isospin: 0.5, quarks: ["u", "s", "b"], state: 1, charge: 0.0, constituentTypes: [0,0,0], isospin3: 0.5, decayTime: 7.56565e-22, cp: 0), // PDG B161W/2026; hbar / total width
    Hadron(name: "Xi*(5955)-b", mass: 5955.5, spin: 1.5, isospin: 0.5, quarks: ["d", "s", "b"], state: 1, charge: -1.0, constituentTypes: [0,0,0], isospin3: -0.5, decayTime: 4.60288e-22, cp: 0), // PDG B170W/2026; hbar / total width
    Hadron(name: "Omega−b", mass: 6045.8, spin: 0.5, isospin: 0.0, quarks: ["s", "s", "b"], state: 1, charge: -1.0, constituentTypes: [0,0,0], isospin3: 0, decayTime: 1.64e-12, cp: 0), // PDG 2026 baryons summary p. 67, mean life; corrected original lifetime
    Hadron(name: "Lambda(6070)0b", mass: 6072.3, spin: 0.5, isospin: 0.0, quarks: ["u", "d", "b"], state: 3, charge: 0.0, constituentTypes: [0,0,0], isospin3: 0.0, decayTime: 9.14183e-24, cp: 0), // PDG B197W/2026; hbar / total width
    Hadron(name: "Sigma(6097)+b", mass: 6095.8, spin: 1.5, isospin: 1.0, quarks: ["u", "u", "b"], state: 2, charge: 1.0, constituentTypes: [0,0,0], isospin3: 1.0, decayTime: 2.12326e-23, cp: 0), // PDG B181W/2026; hbar / total width
    Hadron(name: "Sigma(6097)-b", mass: 6098.0, spin: 1.5, isospin: 1.0, quarks: ["d", "d", "b"], state: 2, charge: -1.0, constituentTypes: [0,0,0], isospin3: -1.0, decayTime: 2.27755e-23, cp: 0), // PDG B182W/2026; hbar / total width
    Hadron(name: "Lambda(6146)0b", mass: 6146.2, spin: 1.5, isospin: 0.0, quarks: ["u", "d", "b"], state: 3, charge: 0.0, constituentTypes: [0,0,0], isospin3: 0.0, decayTime: 2.2697e-22, cp: 0), // PDG B187W/2026; hbar / total width
    Hadron(name: "Lambda(6152)0b", mass: 6152.5, spin: 2.5, isospin: 0.0, quarks: ["u", "d", "b"], state: 3, charge: 0.0, constituentTypes: [0,0,0], isospin3: 0.0, decayTime: 3.13434e-22, cp: 0), // PDG B188W/2026; hbar / total width
    Hadron(name: "N(1440)+", mass: 1440.0, spin: 0.5, isospin: 0.5, quarks: ["u", "u", "d"], state: 3,  orbital: 0, charge: 1.0, constituentTypes: [0,0,0], isospin3: 0.5, decayTime: 1.88061e-24, cp: 0), // PDG B061W/2026; width range 250 to 350 to 450 MeV; representative lifetime from central width
    Hadron(name: "N(1440)0", mass: 1440.0, spin: 0.5, isospin: 0.5, quarks: ["u", "d", "d"], state: 3,  orbital: 0, charge: 0.0, constituentTypes: [0,0,0], isospin3: -0.5, decayTime: 1.88061e-24, cp: 0), // PDG B061W/2026; width range 250 to 350 to 450 MeV; representative lifetime from central width
    Hadron(name: "N(1520)+", mass: 1515.0, spin: 1.5, isospin: 0.5, quarks: ["u", "u", "d"], state: 2,  orbital: 1, charge: 1.0, constituentTypes: [0,0,0], isospin3: 0.5, decayTime: 5.98375e-24, cp: 0), // PDG B062W/2026; width range 100 to 110 to 120 MeV; representative lifetime from central width
    Hadron(name: "N(1520)0", mass: 1515.0, spin: 1.5, isospin: 0.5, quarks: ["u", "d", "d"], state: 2,  orbital: 1, charge: 0.0, constituentTypes: [0,0,0], isospin3: -0.5, decayTime: 5.98375e-24, cp: 0), // PDG B062W/2026; width range 100 to 110 to 120 MeV; representative lifetime from central width
    Hadron(name: "N(1535)+", mass: 1530.0, spin: 0.5, isospin: 0.5, quarks: ["u", "u", "d"], state: 2,  orbital: 1, charge: 1.0, constituentTypes: [0,0,0], isospin3: 0.5, decayTime: 4.38808e-24, cp: 0), // PDG B063W/2026; width range 125 TO 150 TO 175 MeV; representative lifetime from central width
    Hadron(name: "N(1535)0", mass: 1530.0, spin: 0.5, isospin: 0.5, quarks: ["u", "d", "d"], state: 2,  orbital: 1, charge: 0.0, constituentTypes: [0,0,0], isospin3: -0.5, decayTime: 4.38808e-24, cp: 0), // PDG B063W/2026; width range 125 TO 150 TO 175 MeV; representative lifetime from central width
    Hadron(name: "N(1675)+", mass: 1675.0, spin: 2.5, isospin: 0.5, quarks: ["u", "u", "d"], state: 2,  orbital: 1, charge: 1.0, constituentTypes: [0,0,0], isospin3: 0.5, decayTime: 4.53939e-24, cp: 0), // PDG B064W/2026; width range 130 to 145 to 160 MeV; representative lifetime from central width
    Hadron(name: "N(1675)0", mass: 1675.0, spin: 2.5, isospin: 0.5, quarks: ["u", "d", "d"], state: 2,  orbital: 1, charge: 0.0, constituentTypes: [0,0,0], isospin3: -0.5, decayTime: 4.53939e-24, cp: 0), // PDG B064W/2026; width range 130 to 145 to 160 MeV; representative lifetime from central width
    Hadron(name: "N(1680)+", mass: 1685.0, spin: 2.5, isospin: 0.5, quarks: ["u", "u", "d"], state: 3,  orbital: 2, charge: 1.0, constituentTypes: [0,0,0], isospin3: 0.5, decayTime: 5.4851e-24, cp: 0), // PDG B065W/2026; width range 115 to 120 to 130 MeV; representative lifetime from central width
    Hadron(name: "N(1680)0", mass: 1685.0, spin: 2.5, isospin: 0.5, quarks: ["u", "d", "d"], state: 3,  orbital: 2, charge: 0.0, constituentTypes: [0,0,0], isospin3: -0.5, decayTime: 5.4851e-24, cp: 0), // PDG B065W/2026; width range 115 to 120 to 130 MeV; representative lifetime from central width
    Hadron(name: "N(1720)+", mass: 1720.0, spin: 1.5, isospin: 0.5, quarks: ["u", "u", "d"], state: 3,  orbital: 2, charge: 1.0, constituentTypes: [0,0,0], isospin3: 0.5, decayTime: 2.63285e-24, cp: 0), // PDG B015W/2026; width range 150 to 250 to 400 MeV; representative lifetime from central width
    Hadron(name: "N(1720)0", mass: 1720.0, spin: 1.5, isospin: 0.5, quarks: ["u", "d", "d"], state: 3,  orbital: 2, charge: 0.0, constituentTypes: [0,0,0], isospin3: -0.5, decayTime: 2.63285e-24, cp: 0), // PDG B015W/2026; width range 150 to 250 to 400 MeV; representative lifetime from central width
    Hadron(name: "Delta(1600)++", mass: 1570.0, spin: 1.5, isospin: 1.5, quarks: ["u", "u", "u"], state: 3,  orbital: 0, charge: 2.0, constituentTypes: [0,0,0], isospin3: 1.5, decayTime: 2.63285e-24, cp: 0), // PDG B019W/2026; width range 200 to 250 to 300 MeV; representative lifetime from central width
    Hadron(name: "Delta(1600)+", mass: 1570.0, spin: 1.5, isospin: 1.5, quarks: ["u", "u", "d"], state: 3,  orbital: 0, charge: 1.0, constituentTypes: [0,0,0], isospin3: 0.5, decayTime: 2.63285e-24, cp: 0), // PDG B019W/2026; width range 200 to 250 to 300 MeV; representative lifetime from central width
    Hadron(name: "Delta(1600)0", mass: 1570.0, spin: 1.5, isospin: 1.5, quarks: ["u", "d", "d"], state: 3,  orbital: 0, charge: 0.0, constituentTypes: [0,0,0], isospin3: -0.5, decayTime: 2.63285e-24, cp: 0), // PDG B019W/2026; width range 200 to 250 to 300 MeV; representative lifetime from central width
    Hadron(name: "Delta(1600)-", mass: 1570.0, spin: 1.5, isospin: 1.5, quarks: ["d", "d", "d"], state: 3,  orbital: 0, charge: -1.0, constituentTypes: [0,0,0], isospin3: -1.5, decayTime: 2.63285e-24, cp: 0), // PDG B019W/2026; width range 200 to 250 to 300 MeV; representative lifetime from central width
    Hadron(name: "Delta(1620)++", mass: 1610.0, spin: 0.5, isospin: 1.5, quarks: ["u", "u", "u"], state: 2,  orbital: 1, charge: 2.0, constituentTypes: [0,0,0], isospin3: 1.5, decayTime: 5.06317e-24, cp: 0), // PDG B082W/2026; width range 110 to 130 to 150 MeV; representative lifetime from central width
    Hadron(name: "Delta(1620)+", mass: 1610.0, spin: 0.5, isospin: 1.5, quarks: ["u", "u", "d"], state: 2,  orbital: 1, charge: 1.0, constituentTypes: [0,0,0], isospin3: 0.5, decayTime: 5.06317e-24, cp: 0), // PDG B082W/2026; width range 110 to 130 to 150 MeV; representative lifetime from central width
    Hadron(name: "Delta(1620)0", mass: 1610.0, spin: 0.5, isospin: 1.5, quarks: ["u", "d", "d"], state: 2,  orbital: 1, charge: 0.0, constituentTypes: [0,0,0], isospin3: -0.5, decayTime: 5.06317e-24, cp: 0), // PDG B082W/2026; width range 110 to 130 to 150 MeV; representative lifetime from central width
    Hadron(name: "Delta(1620)-", mass: 1610.0, spin: 0.5, isospin: 1.5, quarks: ["d", "d", "d"], state: 2,  orbital: 1, charge: -1.0, constituentTypes: [0,0,0], isospin3: -1.5, decayTime: 5.06317e-24, cp: 0), // PDG B082W/2026; width range 110 to 130 to 150 MeV; representative lifetime from central width
    Hadron(name: "Delta(1700)++", mass: 1710.0, spin: 1.5, isospin: 1.5, quarks: ["u", "u", "u"], state: 2,  orbital: 1, charge: 2.0, constituentTypes: [0,0,0], isospin3: 1.5, decayTime: 2.19404e-24, cp: 0), // PDG B010W/2026; width range 220 to 300 to 380 MeV; representative lifetime from central width
    Hadron(name: "Delta(1700)+", mass: 1710.0, spin: 1.5, isospin: 1.5, quarks: ["u", "u", "d"], state: 2,  orbital: 1, charge: 1.0, constituentTypes: [0,0,0], isospin3: 0.5, decayTime: 2.19404e-24, cp: 0), // PDG B010W/2026; width range 220 to 300 to 380 MeV; representative lifetime from central width
    Hadron(name: "Delta(1700)0", mass: 1710.0, spin: 1.5, isospin: 1.5, quarks: ["u", "d", "d"], state: 2,  orbital: 1, charge: 0.0, constituentTypes: [0,0,0], isospin3: -0.5, decayTime: 2.19404e-24, cp: 0), // PDG B010W/2026; width range 220 to 300 to 380 MeV; representative lifetime from central width
    Hadron(name: "Delta(1700)-", mass: 1710.0, spin: 1.5, isospin: 1.5, quarks: ["d", "d", "d"], state: 2,  orbital: 1, charge: -1.0, constituentTypes: [0,0,0], isospin3: -1.5, decayTime: 2.19404e-24, cp: 0), // PDG B010W/2026; width range 220 to 300 to 380 MeV; representative lifetime from central width
    Hadron(name: "Delta(1905)++", mass: 1880.0, spin: 2.5, isospin: 1.5, quarks: ["u", "u", "u"], state: 3,  orbital: 2, charge: 2.0, constituentTypes: [0,0,0], isospin3: 1.5, decayTime: 1.99458e-24, cp: 0), // PDG B011W/2026; width range 270 to 330 to 400 MeV; representative lifetime from central width
    Hadron(name: "Delta(1905)+", mass: 1880.0, spin: 2.5, isospin: 1.5, quarks: ["u", "u", "d"], state: 3,  orbital: 2, charge: 1.0, constituentTypes: [0,0,0], isospin3: 0.5, decayTime: 1.99458e-24, cp: 0), // PDG B011W/2026; width range 270 to 330 to 400 MeV; representative lifetime from central width
    Hadron(name: "Delta(1905)0", mass: 1880.0, spin: 2.5, isospin: 1.5, quarks: ["u", "d", "d"], state: 3,  orbital: 2, charge: 0.0, constituentTypes: [0,0,0], isospin3: -0.5, decayTime: 1.99458e-24, cp: 0), // PDG B011W/2026; width range 270 to 330 to 400 MeV; representative lifetime from central width
    Hadron(name: "Delta(1905)-", mass: 1880.0, spin: 2.5, isospin: 1.5, quarks: ["d", "d", "d"], state: 3,  orbital: 2, charge: -1.0, constituentTypes: [0,0,0], isospin3: -1.5, decayTime: 1.99458e-24, cp: 0), // PDG B011W/2026; width range 270 to 330 to 400 MeV; representative lifetime from central width
    Hadron(name: "Lambda(1670)0", mass: 1674.0, spin: 0.5, isospin: 0.0, quarks: ["u", "d", "s"], state: 2,  orbital: 1, charge: 0.0, constituentTypes: [0,0,0], isospin3: 0.0, decayTime: 2.19404e-23, cp: 0), // PDG B040W/2026; width range 25 to 30 to 35 MeV; representative lifetime from central width
    Hadron(name: "Lambda(1830)0", mass: 1825.0, spin: 2.5, isospin: 0.0, quarks: ["u", "d", "s"], state: 2,  orbital: 1, charge: 0.0, constituentTypes: [0,0,0], isospin3: 0.0, decayTime: 7.31347e-24, cp: 0), // PDG B056W/2026; width range 60 to 90 to 120 MeV; representative lifetime from central width
    Hadron(name: "Lambda(1890)0", mass: 1890.0, spin: 1.5, isospin: 0.0, quarks: ["u", "d", "s"], state: 3,  orbital: 2, charge: 0.0, constituentTypes: [0,0,0], isospin3: 0.0, decayTime: 5.4851e-24, cp: 0), // PDG B060W/2026; width range 80 to 120 to 160 MeV; representative lifetime from central width
    Hadron(name: "Sigma(1660)+", mass: 1660.0, spin: 0.5, isospin: 1.0, quarks: ["u", "u", "s"], state: 3,  orbital: 0, charge: 1.0, constituentTypes: [0,0,0], isospin3: 1.0, decayTime: 3.29106e-24, cp: 0), // PDG B079W/2026; width range 100 to 200 to 300 MeV; representative lifetime from central width
    Hadron(name: "Sigma(1660)0", mass: 1660.0, spin: 0.5, isospin: 1.0, quarks: ["u", "d", "s"], state: 3,  orbital: 0, charge: 0.0, constituentTypes: [0,0,0], isospin3: 0.0, decayTime: 3.29106e-24, cp: 0), // PDG B079W/2026; width range 100 to 200 to 300 MeV; representative lifetime from central width
    Hadron(name: "Sigma(1660)-", mass: 1660.0, spin: 0.5, isospin: 1.0, quarks: ["d", "d", "s"], state: 3,  orbital: 0, charge: -1.0, constituentTypes: [0,0,0], isospin3: -1.0, decayTime: 3.29106e-24, cp: 0), // PDG B079W/2026; width range 100 to 200 to 300 MeV; representative lifetime from central width
    Hadron(name: "Sigma(1670)+", mass: 1675.0, spin: 1.5, isospin: 1.0, quarks: ["u", "u", "s"], state: 2,  orbital: 1, charge: 1.0, constituentTypes: [0,0,0], isospin3: 1.0, decayTime: 9.40303e-24, cp: 0), // PDG B044W/2026; width range 40 to 70 to 100 MeV; representative lifetime from central width
    Hadron(name: "Sigma(1670)0", mass: 1675.0, spin: 1.5, isospin: 1.0, quarks: ["u", "d", "s"], state: 2,  orbital: 1, charge: 0.0, constituentTypes: [0,0,0], isospin3: 0.0, decayTime: 9.40303e-24, cp: 0), // PDG B044W/2026; width range 40 to 70 to 100 MeV; representative lifetime from central width
    Hadron(name: "Sigma(1670)-", mass: 1675.0, spin: 1.5, isospin: 1.0, quarks: ["d", "d", "s"], state: 2,  orbital: 1, charge: -1.0, constituentTypes: [0,0,0], isospin3: -1.0, decayTime: 9.40303e-24, cp: 0), // PDG B044W/2026; width range 40 to 70 to 100 MeV; representative lifetime from central width
    Hadron(name: "Sigma(1750)+", mass: 1750.0, spin: 0.5, isospin: 1.0, quarks: ["u", "u", "s"], state: 2,  orbital: 1, charge: 1.0, constituentTypes: [0,0,0], isospin3: 1.0, decayTime: 4.38808e-24, cp: 0), // PDG B057W/2026; width range 100 to 150 to 200 MeV; representative lifetime from central width
    Hadron(name: "Sigma(1750)0", mass: 1750.0, spin: 0.5, isospin: 1.0, quarks: ["u", "d", "s"], state: 2,  orbital: 1, charge: 0.0, constituentTypes: [0,0,0], isospin3: 0.0, decayTime: 4.38808e-24, cp: 0), // PDG B057W/2026; width range 100 to 150 to 200 MeV; representative lifetime from central width
    Hadron(name: "Sigma(1750)-", mass: 1750.0, spin: 0.5, isospin: 1.0, quarks: ["d", "d", "s"], state: 2,  orbital: 1, charge: -1.0, constituentTypes: [0,0,0], isospin3: -1.0, decayTime: 4.38808e-24, cp: 0), // PDG B057W/2026; width range 100 to 150 to 200 MeV; representative lifetime from central width
    Hadron(name: "Sigma(1775)+", mass: 1775.0, spin: 2.5, isospin: 1.0, quarks: ["u", "u", "s"], state: 2,  orbital: 1, charge: 1.0, constituentTypes: [0,0,0], isospin3: 1.0, decayTime: 5.4851e-24, cp: 0), // PDG B045W/2026; width range 105 TO 120 TO 135 MeV; representative lifetime from central width
    Hadron(name: "Sigma(1775)0", mass: 1775.0, spin: 2.5, isospin: 1.0, quarks: ["u", "d", "s"], state: 2,  orbital: 1, charge: 0.0, constituentTypes: [0,0,0], isospin3: 0.0, decayTime: 5.4851e-24, cp: 0), // PDG B045W/2026; width range 105 TO 120 TO 135 MeV; representative lifetime from central width
    Hadron(name: "Sigma(1775)-", mass: 1775.0, spin: 2.5, isospin: 1.0, quarks: ["d", "d", "s"], state: 2,  orbital: 1, charge: -1.0, constituentTypes: [0,0,0], isospin3: -1.0, decayTime: 5.4851e-24, cp: 0), // PDG B045W/2026; width range 105 TO 120 TO 135 MeV; representative lifetime from central width
    Hadron(name: "Sigma(1915)+", mass: 1915.0, spin: 2.5, isospin: 1.0, quarks: ["u", "u", "s"], state: 3,  orbital: 2, charge: 1.0, constituentTypes: [0,0,0], isospin3: 1.0, decayTime: 5.4851e-24, cp: 0), // PDG B046W/2026; width range 80 TO 120 TO 160 MeV; representative lifetime from central width
    Hadron(name: "Sigma(1915)0", mass: 1915.0, spin: 2.5, isospin: 1.0, quarks: ["u", "d", "s"], state: 3,  orbital: 2, charge: 0.0, constituentTypes: [0,0,0], isospin3: 0.0, decayTime: 5.4851e-24, cp: 0), // PDG B046W/2026; width range 80 TO 120 TO 160 MeV; representative lifetime from central width
    Hadron(name: "Sigma(1915)-", mass: 1915.0, spin: 2.5, isospin: 1.0, quarks: ["d", "d", "s"], state: 3,  orbital: 2, charge: -1.0, constituentTypes: [0,0,0], isospin3: -1.0, decayTime: 5.4851e-24, cp: 0), // PDG B046W/2026; width range 80 TO 120 TO 160 MeV; representative lifetime from central width
]

struct Hadron {
    let name: String
    let mass: Double
    let spin: Double
    let isospin: Double
    let quarks: [String]
    let state: Int
    let orbital: Int
    let charge: Double
    let constituentTypes: [Int]
    let asymmetry: Double
    let isospin3: Double
    let decayTime: Double
    let cp: Double
    
    init(
        name: String,
        mass: Double,
        spin: Double,
        isospin: Double,
        quarks: [String],
        state: Int,
        orbital: Int = 0,
        charge: Double,
        constituentTypes: [Int],
        asymmetry: Double = 0.0,
        isospin3: Double,
        decayTime: Double,
        cp: Double = 0.0,
    ) {
        self.name = name
        self.mass = mass
        self.spin = spin
        self.isospin = isospin
        self.quarks = quarks
        self.state = state
        self.orbital = orbital
        self.charge = charge
        self.constituentTypes = constituentTypes
        self.asymmetry = asymmetry
        self.isospin3 = isospin3
        self.decayTime = decayTime
        self.cp = cp
    }
}

func gate(_ condition: Bool) -> Double { condition ? 1.0 : 0.0 }

// --- Constants ---
let h = 6.582119569e-22

let deltaE: [String: Double] = [
    "u":  2.49296e-25,    // Stabilizing
    "d":  2.49299e-25,    // Weakly destabilizing
    "s":  6.330e-14,      // Strongly destabilizing
    "c":  1.291e-9,       // Rapidly destabilizing
    "b":  4.478e-10,      // Moderately destabilizing
    "t":  1.316e3         // Instantly decaying
]

func deltaEbase(for quarks: [String]) -> Double {
    //Hadron
    var total = 0.0

    for q in quarks {
        switch q {
        case "u":
            total += deltaE["u"]!
        case "d":
            total += deltaE["d"]!
        case "s":
            total += deltaE["s"]!
        case "c":
            total += deltaE["c"]!
        case "b":
            total += deltaE["b"]!
        case "t":
            total += deltaE["t"]!
        default:
            total += 0
        }
    }

    return total
}

func nQuarks(for quarks: [String]) -> [Double] {
    //Hadron
    var total = 0.0

    //Qu, Qd, Qs, Qc, Qb, Qt
    var Q: [Double] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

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
            total += 0
        }
    }

    return Q
}

// MARK: - Quantum configuration (same feature vocabulary as HadronMasses.swift)
//
// No measured mass, particle name or observed decay time enters this operator.
// The additional decay fields are retained for physically motivated rules.
struct DecayConfiguration {
    let hadron: Hadron
    let NQ: [Double]

    init(hadron: Hadron) {
        self.hadron = hadron
        self.NQ = nQuarks(for: hadron.quarks)
    }

    // Constituent count and configuration labels.
    var Q: Int { hadron.quarks.count }
    var state: Int { hadron.state }
    var S: Double { hadron.spin }
    var I: Double { hadron.isospin }
    var I3: Double { hadron.isospin3 }
    var L: Int { hadron.orbital }
    var A: Double { hadron.asymmetry }
    var charge: Double { hadron.charge }
    var cp: Double { hadron.cp }
    var constituentTypes: [Int] { hadron.constituentTypes }

    // Flavor occupancy.
    var Nu: Double { NQ[0] }
    var Nd: Double { NQ[1] }
    var Ns: Double { NQ[2] }
    var Nc: Double { NQ[3] }
    var Nb: Double { NQ[4] }
    var Nt: Double { NQ[5] }

    // Flavor presence.
    var Fu: Double { gate(Nu > 0) }
    var Fd: Double { gate(Nd > 0) }
    var Fs: Double { gate(Ns > 0) }
    var Fc: Double { gate(Nc > 0) }
    var Fb: Double { gate(Nb > 0) }
    var Ft: Double { gate(Nt > 0) }

    // Flavor-pair gates (matching the mass code's convention).
    var Pud: Double { Fu * Fd }
    var Pus: Double { Fu * Fs }
    var Puc: Double { Fu * Fc }
    var Pub: Double { Fu * Fb }
    var Put: Double { Fu * Ft }
    var Pds: Double { Fd * Fs }
    var Pdc: Double { Fd * Fc }
    var Pdb: Double { Fd * Fb }
    var Pdt: Double { Fd * Ft }
    var Psc: Double { Fs * Fc }
    var Psb: Double { Fs * Fb }
    var Pst: Double { Fs * Ft }
    var Pcb: Double { Fc * Fb }
    var Pct: Double { Fc * Ft }
    var Pbt: Double { Fb * Ft }

    // Same-flavor pair/triple gates; as in the mass code, exact occupancy.
    var Puu: Double { gate(Nu == 2) }
    var Pdd: Double { gate(Nd == 2) }
    var Pss: Double { gate(Ns == 2) }
    var Pcc: Double { gate(Nc == 2) }
    var Pbb: Double { gate(Nb == 2) }
    var Ptt: Double { gate(Nt == 2) }
    var Puuu: Double { gate(Nu == 3) }
    var Pddd: Double { gate(Nd == 3) }
    var Psss: Double { gate(Ns == 3) }
}

// Representation II: shared meson and baryon numerical bases.
private let baseA: Double = 2.0 + sqrt(3.0)
private let baseB: Double = 5.0 + 1.0 / sqrt(5.0)
private let baseC: Double = sqrt(1.0 + sqrt(2.0))
private let root2: Double = baseC * baseC - 1.0
private let root3: Double = baseA - 2.0
private let root5: Double = 1.0 / (baseB - 5.0)
private let root6: Double = root2 * root3
private let root10: Double = root2 * root5
private let root11: Double = sqrt(2.0 * 5.0 + 1.0)
private let root17: Double = sqrt(3.0 * 5.0 + 2.0)
private let rootA: Double = sqrt(baseA)
private let rootB: Double = sqrt(baseB)
private let fivePlusRoot5: Double = 5.0 + root5
private let quarterSum: Double = (3.0 + root5) / 4.0

// Shared by strange baryon state rules and the uss/dss flavor correction.
private let strangeBaryonWeight: Double = 3.0 * root2 / 4.0
private let baryonState3StrangeWeight: Double = 5.0 * strangeBaryonWeight

private func lightBaryonWeight(_ base: Double, _ Nd: Double) -> Double {
    let epsilon = (deltaE["d"]! / deltaE["u"]! - 1.0) / 3.0
    return base * (1.0 + epsilon * Nd)
}

func stateDecay(_ c: DecayConfiguration) -> Double {
    let Q = c.Q
    let n = c.state
    let spin = c.S
    let isospin = c.I
    let orbital = c.L
    let asymmetry = c.A
    let cp = c.cp
    let charge = c.charge

    let Fc = c.Fc
    let Fb = c.Fb
    let Pud = c.Pud
    let Pus = c.Pus
    let Puc = c.Puc
    let Pub = c.Pub
    let Pds = c.Pds
    let Pdc = c.Pdc
    let Pdb = c.Pdb
    let Psc = c.Psc
    let Psb = c.Psb
    let Pss = c.Pss
    let Pcc = c.Pcc
    let Pbb = c.Pbb
    let Nu = c.Nu
    let Nd = c.Nd
    let Ns = c.Ns
    let Puu = c.Puu
    let Pdd = c.Pdd
    let Psss = c.Psss
    let Pcb = c.Pcb
    let Puuu = c.Puuu
    let Pddd = c.Pddd

    var stateFactor: Double = 1.0

    if Q == 2 {
        // Rep II mesons: 65 expressions across 85 calibrated gates.
        switch n {
        case 1:
            stateFactor *= pow(4.0 * root6 / 5.0, gate(spin == 0.0 && isospin == 1.0 && Pud == 1 && cp == 0.0))
            stateFactor *= pow(5.0 + sqrt(rootA), gate(spin == 0.0 && isospin == 1.0 && Pud == 1 && cp == -1.0))
            stateFactor *= pow(15.0 / 4.0, gate(spin == 0.0 && isospin == 0.0 && Pud == 1))
            stateFactor *= pow(1.0 / 3.0, gate(spin == 1.0 && isospin == 1.0 && asymmetry == 1.0 && Pud == 1))
            stateFactor *= pow(5.0 / (6.0 * root6), gate(spin == 1.0 && isospin == 1.0 && asymmetry == 0.0 && Pud == 1))
            stateFactor *= pow(3.0 * rootA, gate(spin == 1.0 && isospin == 0.0 && Pud == 1))
            stateFactor *= pow(4.0 / (5.0 * root3), gate(spin == 2.0 && isospin == 1.0 && Pud == 1))
            stateFactor *= pow(6.0 / 5.0, gate(spin == 0.0 && Pus == 1))
            stateFactor *= pow(quarterSum, gate(spin == 1.0 && Pus == 1))
            stateFactor *= pow(4.0 / 5.0, gate(spin == 0.0 && Puc == 1))
            stateFactor *= pow(root5 / 2.0, gate(spin == 0.0 && Pub == 1))
            stateFactor *= pow(2.0 * root6, gate(spin == 0.0 && Pds == 1 && cp == 0.0))
            stateFactor *= pow(5.0 * root3, gate(spin == 0.0 && Pds == 1 && cp == 1.0))
            stateFactor *= pow(3.0 / root5, gate(spin == 1.0 && Pds == 1))
            stateFactor *= pow(5.0 / root6, gate(spin == 0.0 && Pdc == 1))
            stateFactor *= pow(baseC, gate(spin == 1.0 && Pdc == 1))
            stateFactor *= pow(root17 / 4.0, gate(spin == 0.0 && Pdb == 1))
            stateFactor *= pow(24.0 * root2 / 5.0, gate(spin == 0.0 && Pss == 1))
            stateFactor *= pow(root3 / 6.0, gate(spin == 1.0 && Pss == 1))
            stateFactor *= pow(root17 / 4.0, gate(spin == 0.0 && Psb == 1))
            stateFactor *= pow(3.0 / root5, gate(spin == 0.0 && Pcb == 1))
            stateFactor *= pow(root3 / 2.0, gate(spin == 0.0 && orbital == 0 && Pcc == 1))
            stateFactor *= pow(2.0 * root2, gate(spin == 1.0 && orbital == 0 && Pcc == 1))
            stateFactor *= pow(root17 / 2.0, gate(spin == 0.0 && orbital == 1 && Pcc == 1))
            stateFactor *= pow(1.0 / root10, gate(spin == 1.0 && orbital == 1 && Pcc == 1 && asymmetry == 0.0))
            stateFactor *= pow(2.0 / 15.0, gate(spin == 2.0 && orbital == 1 && Pcc == 1))
            stateFactor *= pow(2.0 / root5, gate(spin == 0.0 && orbital == 0 && Pbb == 1))
            stateFactor *= pow(4.0 / root6, gate(spin == 1.0 && orbital == 0 && Pbb == 1))
            stateFactor *= pow(1.0 / 3.0, gate(spin == 1.0 && orbital == 1 && Pcc == 1 && asymmetry == 1.0))
        case 2:
            stateFactor *= pow(8.0 / 3.0, gate(spin == 2.0 && isospin == 0.0 && Pud == 1))
            stateFactor *= pow(9.0, gate(spin == 0.0 && isospin == 0.0 && Pud == 1))
            stateFactor *= pow(root3, gate(spin == 1.0 && isospin == 0.0 && Pud == 1))
            stateFactor *= pow(5.0 / 4.0, gate(spin == 1.0 && isospin == 1.0 && Pud == 1))
            stateFactor *= pow(rootA, gate(spin == 0.0 && isospin == 1.0 && Pud == 1))
            stateFactor *= pow(6.0 * root2, gate(Pss == 1))
            stateFactor *= pow(5.0 + 1.0 / root3, gate(spin == 0.0 && (Puc == 1 || Pdc == 1)))
            stateFactor *= pow(4.0 * 4.0 * (6.0 / rootB), gate(spin == 1.0 && ((Puc == 1 && asymmetry == 0.0) || Pdc == 1)))
            stateFactor *= pow(5.0 * baseB, gate(spin == 2.0 && (Puc == 1 || Pdc == 1)))
            stateFactor *= pow(6.0 * rootB, gate(spin == 1.0 && orbital == 1 && Psc == 1))
            stateFactor *= pow(3.0 * 3.0 * baseB * baseC, gate(spin == 2.0 && orbital == 0 && Psc == 1))
            stateFactor *= pow(root5, gate(spin == 0.0 && Pcc == 1))
            stateFactor *= pow(6.0 * 6.0 * root6, gate(spin == 1.0 && Pcc == 1))
            stateFactor *= pow(2.0 * fivePlusRoot5, gate(spin == 1.0 && Pub == 1))
            stateFactor *= pow(4.0 * baseB, gate(spin == 2.0 && Pub == 1))
            stateFactor *= pow(3.0 * baseB, gate(spin == 1.0 && Pdb == 1))
            stateFactor *= pow(5.0 * baseA, gate(spin == 2.0 && Pdb == 1))
            stateFactor *= pow(2.0 * root2, gate(spin == 1.0 && orbital == 0 && Pbb == 1))
            stateFactor *= pow(baseB / 2.0, gate(spin == 1.0 && orbital == 0 && (Pus == 1 || Pds == 1)))
            stateFactor *= pow(rootB, gate(spin == 0.0 && orbital == 1 && (Pus == 1 || Pds == 1)))
            stateFactor *= pow(5.0 + sqrt(rootA), gate(spin == 2.0 && orbital == 1 && Pus == 1))
            stateFactor *= pow(3.0 * rootA, gate(spin == 2.0 && orbital == 1 && Pds == 1))
            stateFactor *= pow(9.0, gate(spin == 1.0 && Psb == 1))
            stateFactor *= pow(3.0, gate(spin == 2.0 && Psb == 1))
            stateFactor *= pow(root17, gate(spin == 1.0 && orbital == 0 && Puc == 1 && asymmetry == 1.0))
        case 3:
            stateFactor *= pow(root11, gate(spin == 1.0 && isospin == 0.0 && Pud == 1))
            stateFactor *= pow(2.0 * baseC, gate(spin == 3.0 && isospin == 1.0 && Pud == 1))
            stateFactor *= pow(2.0, gate(spin == 1.0 && isospin == 1.0 && Pud == 1))
            stateFactor *= pow(root17 / 2.0, gate(spin == 0.0 && isospin == 0.0 && Pud == 1))
            stateFactor *= pow(rootB, gate(spin == 0.0 && isospin == 1.0 && Pud == 1))
            stateFactor *= pow(2.0 * fivePlusRoot5, gate(spin == 0.0 && Psc == 1))
            stateFactor *= pow(5.0 * baseB / 3.0, gate(spin == 1.0 && ((orbital == 0 && Puc == 1) || Pdc == 1)))
            stateFactor *= pow(15.0 / root2, gate(spin == 1.0 && Psc == 1))
            stateFactor *= pow(3.0 * root10, gate(spin == 1.0 && Pcc == 1))
            stateFactor *= pow(6.0 * 6.0 * (6.0 / rootB), gate(spin == 3.0 && Pcc == 1))
            stateFactor *= pow(3.0 * root10, gate(spin == 1.0 && Psb == 1))
            stateFactor *= pow(5.0 / root2, gate(spin == 1.0 && Pdb == 1))
            stateFactor *= pow(2.0, gate(spin == 1.0 && Pub == 1))
            stateFactor *= pow(3.0 + root2, gate(spin == 1.0 && orbital == 0 && Pbb == 1))
            stateFactor *= pow(4.0 * root6 / 5.0, gate(spin == 1.0 && orbital == 2 && (Pus == 1 || Pds == 1)))
            stateFactor *= pow(3.0 * quarterSum, gate(spin == 3.0 && orbital == 2 && (Pus == 1 || Pds == 1)))
            stateFactor *= pow(rootA, gate(spin == 2.0 && isospin == 1.0 && orbital == 2 && Pud == 1))
            stateFactor *= pow(quarterSum, gate(spin == 2.0 && isospin == 1.0 && orbital == 1 && Pud == 1))
            stateFactor *= pow(fivePlusRoot5, gate(spin == 1.0 && orbital == 2 && Puc == 1))
            stateFactor *= pow(7.0, gate(spin == 2.0 && orbital == 1 && Puc == 1))
        case 4:
            stateFactor *= pow(24.0 * root2 / 5.0, gate(spin == 0.0 && Pss == 1))
            stateFactor *= pow((3.0 * baseB / 2.0) * spin, gate((spin == 1.0 || spin == 3.0) && Psc == 1))
            stateFactor *= pow(fivePlusRoot5, gate(spin == 1.0 && Pub == 1))
            stateFactor *= pow(5.0 + 1.0 / root3, gate(spin == 1.0 && Pdb == 1))
            stateFactor *= pow(10.0 * root3, gate(spin == 1.0 && Psb == 1))
            stateFactor *= pow(24.0 * root2 / 5.0, gate(spin == 2.0 && Psb == 1))
            stateFactor *= pow(root10, gate(spin == 4.0 && (Pus == 1 || Pds == 1)))
        case 5:
            stateFactor *= pow(baseB, gate((spin == 0 || spin == 1) && Psc == 1))

        case 6:
            stateFactor *= pow(20.0 / 3.0, gate(spin == 0 && isospin == 1 && Pud == 1))
            stateFactor *= pow(rootB, gate(spin == 1 && Pcc == 1))
            stateFactor *= pow(baseA, gate(spin == 1 && Pbb == 1))

        default:
            stateFactor = 1
        }

    } else {
        switch n {
        case 1:
            stateFactor *= pow(sqrt(5.0 + quarterSum), gate(spin == 0.5 && isospin == 0.0 && orbital == 0 && Pud == 1 && Pus == 1))
            stateFactor *= pow(root3 / root5, gate(spin == 0.5 && orbital == 0 && Pus == 1 && Puu == 1))
            stateFactor *= pow(5.0 * root2, gate(spin == 0.5 && isospin == 1.0 && orbital == 0 && Pud == 1 && Pus == 1))
            stateFactor *= pow(fivePlusRoot5 / 5.0, gate(spin == 0.5 && orbital == 0 && Pds == 1 && Pdd == 1))
            stateFactor *= pow(lightBaryonWeight(5.0 * baseB * root2 / 6.0, Nd), gate(spin == 1.5 && orbital == 0 && (Puuu == 1 || Pddd == 1 || (isospin == 1.5 && Pud == 1 && (Puu == 1 || Pdd == 1)))))
            stateFactor *= pow(5.0 + 1.0 / root3, gate(spin == 0.5 && orbital == 0 && Pus == 1 && Pss == 1))
            stateFactor *= pow(root10, gate(spin == 0.5 && orbital == 0 && Pds == 1 && Pss == 1))
            stateFactor *= pow(root2 / 8.0, gate(spin == 1.5 && orbital == 0 && Pus == 1 && Puu == 1))
            stateFactor *= pow(root3 / 12.0, gate(spin == 1.5 && isospin == 1.0 && orbital == 0 && Pud == 1 && Pus == 1))
            stateFactor *= pow(4.0 / 25.0, gate(spin == 1.5 && orbital == 0 && Pds == 1 && Pdd == 1))
            stateFactor *= pow(4.0 * root3 / 5.0, gate(spin == 1.5 && orbital == 0 && Pus == 1 && Pss == 1))
            stateFactor *= pow(4.0 / root10, gate(spin == 1.5 && orbital == 0 && Pds == 1 && Pss == 1))
            stateFactor *= pow(3.0 * root10 / 4.0, gate(spin == 1.5 && orbital == 0 && Psss == 1))
            stateFactor *= pow(rootB / 6.0, gate(spin == 0.5 && isospin == 0.0 && orbital == 0 && Pud == 1 && Puc == 1))
            stateFactor *= pow(24.0 * root2 / 5.0, gate(spin == 0.5 && orbital == 0 && Puc == 1 && Puu == 1))
            stateFactor *= pow(5.0 + 1.0 / root3, gate(spin == 0.5 && isospin == 1.0 && orbital == 0 && Pud == 1 && Puc == 1))
            stateFactor *= pow(7.0, gate(spin == 0.5 && orbital == 0 && Pdc == 1 && Pdd == 1))
            stateFactor *= pow(1.0 - root2 / 2.0, gate(spin == 0.5 && orbital == 0 && Pds == 1 && Psc == 1))
            stateFactor *= pow(root3 / 2.0, gate(spin == 0.5 && orbital == 0 && Pus == 1 && Psc == 1))
            stateFactor *= pow(root3 / 2.0, gate(spin == 1.5 && orbital == 0 && Puc == 1 && Puu == 1))
            stateFactor *= pow(3.0 / 4.0, gate(spin == 1.5 && isospin == 1.0 && orbital == 0 && Pud == 1 && Puc == 1))
            stateFactor *= pow(3.0 * root5 / 8.0, gate(spin == 1.5 && orbital == 0 && Pdc == 1 && Pdd == 1))
            stateFactor *= pow(6.0, gate(spin == 1.5 && orbital == 0 && Pus == 1 && Psc == 1))
            stateFactor *= pow(baseB, gate(spin == 1.5 && orbital == 0 && Pds == 1 && Psc == 1))
            stateFactor *= pow(8.0 / 15.0, gate(spin == 0.5 && orbital == 0 && Psc == 1 && Pss == 1))
            stateFactor *= pow(rootA / 2.0, gate(spin == 0.5 && isospin == 0.0 && orbital == 0 && Pud == 1 && Pub == 1))
            stateFactor *= pow(root17 / 4.0, gate(spin == 0.5 && orbital == 0 && Pus == 1 && Psb == 1))
            stateFactor *= pow(root6 / root5, gate(spin == 0.5 && orbital == 0 && Pds == 1 && Psb == 1))
            stateFactor *= pow(9.0, gate(spin == 0.5 && orbital == 0 && Pub == 1 && Puu == 1))
            stateFactor *= pow(6.0 * root2, gate(spin == 0.5 && orbital == 0 && Pdb == 1 && Pdd == 1))
            stateFactor *= pow(root2 / 3.0, gate(spin == 1.5 && orbital == 0 && Pub == 1 && Puu == 1))
            stateFactor *= pow(root3 / 4.0, gate(spin == 1.5 && orbital == 0 && Pdb == 1 && Pdd == 1))
            stateFactor *= pow(3.0 / 2.0, gate(spin == 0.5 && orbital == 1 && Pds == 1 && Psb == 1))
            stateFactor *= pow(3.0 * root3, gate(spin == 1.5 && orbital == 0 && Pus == 1 && Psb == 1))
            stateFactor *= pow(root10, gate(spin == 1.5 && orbital == 0 && Pds == 1 && Psb == 1))
            stateFactor *= pow(root5 / 2.0, gate(spin == 0.5 && orbital == 0 && Psb == 1 && Pss == 1))
        case 2:
            stateFactor *= pow(4.0 * root10, gate(spin == 0.5 && isospin == 0.0 && orbital == 0 && Pud == 1 && Pus == 1))
            stateFactor *= pow(baseB * fivePlusRoot5, gate(spin == 1.5 && isospin == 0.0 && orbital == 0 && Pud == 1 && Pus == 1))
            stateFactor *= pow(3.0, gate(spin == 1.5 && orbital == 0 && Psss == 1))
            stateFactor *= pow(2.0 * 5.0 * 5.0, gate(spin == 0.5 && isospin == 0.0 && orbital == 0 && Pud == 1 && Puc == 1))
            stateFactor *= pow(2.0 * fivePlusRoot5, gate(spin == 0.5 && orbital == 0 && Pus == 1 && Psc == 1))
            stateFactor *= pow(5.0 * (6.0 / rootB), gate(spin == 0.5 && orbital == 0 && Pds == 1 && Psc == 1))
            stateFactor *= pow(root17 / 2.0, gate(spin == 1.5 && isospin == 1.0 && orbital == 0 && Pud == 1 && Puc == 1))
            stateFactor *= pow(root3, gate(spin == 1.5 && orbital == 0 && Puc == 1 && Puu == 1))
            stateFactor *= pow(4.0 / root5, gate(spin == 1.5 && orbital == 0 && Pdc == 1 && Pdd == 1))
            stateFactor *= pow(2.0 * 5.0 * 6.0, gate(spin == 1.5 && orbital == 0 && Pus == 1 && Psc == 1))
            stateFactor *= pow(6.0 * baseB * baseC, gate(spin == 1.5 && orbital == 0 && Pds == 1 && Psc == 1))
            stateFactor *= pow(6.0 * root3, gate(spin == 2.5 && orbital == 0 && Pds == 1 && Psc == 1))
            stateFactor *= pow(4.0 * baseB * baseC, gate(spin == 0.5 && orbital == 0 && Psc == 1 && Pss == 1))
            stateFactor *= pow(10.0 * baseA, gate(spin == 1.5 && orbital == 0 && Psc == 1 && Pss == 1 && asymmetry == 0.0))
            stateFactor *= pow(fivePlusRoot5 / 5.0, gate(spin == 1.5 && orbital == 0 && Pub == 1 && Puu == 1))
            stateFactor *= pow(baseC, gate(spin == 1.5 && orbital == 0 && Pdb == 1 && Pdd == 1))
            stateFactor *= pow(lightBaryonWeight(24.0 * root2 / 5.0, Nd - 1.0), gate((spin == 1.5 && isospin == 0.5 && orbital == 1 && Pud == 1 && Puu == 1) || (spin == 1.5 && isospin == 0.5 && orbital == 1 && Pud == 1 && Pdd == 1)))
            stateFactor *= pow(lightBaryonWeight(5.0, Nd - 1.0), gate((spin == 0.5 && isospin == 0.5 && orbital == 1 && Pud == 1 && Puu == 1) || (spin == 0.5 && isospin == 0.5 && orbital == 1 && Pud == 1 && Pdd == 1)))
            stateFactor *= pow(lightBaryonWeight(3.0 * root3, Nd - 1.0), gate((spin == 2.5 && isospin == 0.5 && orbital == 1 && Pud == 1 && Puu == 1) || (spin == 2.5 && isospin == 0.5 && orbital == 1 && Pud == 1 && Pdd == 1)))
            stateFactor *= pow(lightBaryonWeight(3.0 * rootA, Nd), gate((spin == 0.5 && orbital == 1 && Puuu == 1) || (spin == 0.5 && isospin == 1.5 && orbital == 1 && Pud == 1 && Puu == 1) || (spin == 0.5 && isospin == 1.5 && orbital == 1 && Pud == 1 && Pdd == 1) || (spin == 0.5 && orbital == 1 && Pddd == 1)))
            stateFactor *= pow(lightBaryonWeight(sqrt(5.0 + quarterSum), Nd), gate((spin == 1.5 && orbital == 1 && Puuu == 1) || (spin == 1.5 && isospin == 1.5 && orbital == 1 && Pud == 1 && Puu == 1) || (spin == 1.5 && isospin == 1.5 && orbital == 1 && Pud == 1 && Pdd == 1) || (spin == 1.5 && orbital == 1 && Pddd == 1)))
            stateFactor *= pow((strangeBaryonWeight * 20.0), gate(spin == 0.5 && isospin == 0.0 && orbital == 1 && Pud == 1 && Pus == 1))
            stateFactor *= pow((strangeBaryonWeight * (20.0 / 3.0)), gate(spin == 2.5 && isospin == 0.0 && orbital == 1 && Pud == 1 && Pus == 1))
            stateFactor *= pow(strangeBaryonWeight * (60.0 / 7.0), gate(spin == 1.5 && orbital == 1 && ((Pus == 1 && Puu == 1) || (isospin == 1.0 && Pud == 1 && Pus == 1) || (Pds == 1 && Pdd == 1))))
            stateFactor *= pow(strangeBaryonWeight * (4.0), gate(spin == 0.5 && orbital == 1 && ((Pus == 1 && Puu == 1) || (isospin == 1.0 && Pud == 1 && Pus == 1) || (Pds == 1 && Pdd == 1))))
            stateFactor *= pow(strangeBaryonWeight * (5.0), gate(spin == 2.5 && orbital == 1 && ((Pus == 1 && Puu == 1) || (isospin == 1.0 && Pud == 1 && Pus == 1) || (Pds == 1 && Pdd == 1))))
        case 3:
            stateFactor *= pow((strangeBaryonWeight * 3.0), gate(spin == 0.5 && isospin == 0.0 && Pud == 1 && Pus == 1))
            stateFactor *= pow((strangeBaryonWeight * (60.0 / 7.0)), gate(spin == 1.5 && isospin == 0.0 && orbital == 0 && Pud == 1 && Pus == 1))
            stateFactor *= pow(3.0 * root10 / 5.0, gate(spin == 1.5 && isospin == 0.0 && orbital == 0 && Pud == 1 && Puc == 1))
            stateFactor *= pow(3.0 * 3.0 * (6.0 / rootB), gate(spin == 2.5 && isospin == 0.0 && Pud == 1 && Puc == 1))
            stateFactor *= pow(sqrt(5.0 + quarterSum), gate(spin == 0.5 && isospin == 0.0 && Pud == 1 && Puc == 1))
            stateFactor *= pow(5.0 * quarterSum, gate(spin == 1.5 && isospin == 0.0 && orbital == 1 && Pud == 1 && Puc == 1))
            stateFactor *= pow(25.0 / 4.0, gate(spin == 0.5 && isospin == 0.0 && Pud == 1 && Pub == 1))
            stateFactor *= pow(baseC, gate(spin == 1.5 && isospin == 0.0 && Pud == 1 && Pub == 1))
            stateFactor *= pow(3.0 / root2, gate(spin == 2.5 && isospin == 0.0 && Pud == 1 && Pub == 1))
            stateFactor *= pow(lightBaryonWeight(3.0 / root2, Nd - 1.0), gate((spin == 0.5 && isospin == 0.5 && Pud == 1 && Puu == 1) || (spin == 0.5 && isospin == 0.5 && Pud == 1 && Pdd == 1)))
            stateFactor *= pow(lightBaryonWeight(25.0 / 4.0, Nd - 1.0), gate((spin == 2.5 && isospin == 0.5 && orbital == 2 && Pud == 1 && Puu == 1) || (spin == 2.5 && isospin == 0.5 && orbital == 2 && Pud == 1 && Pdd == 1)))
            stateFactor *= pow(lightBaryonWeight(3.0, Nd - 1.0), gate((spin == 1.5 && isospin == 0.5 && orbital == 2 && Pud == 1 && Puu == 1) || (spin == 1.5 && isospin == 0.5 && orbital == 2 && Pud == 1 && Pdd == 1)))
            stateFactor *= pow(lightBaryonWeight(3.0, Nd), gate((spin == 1.5 && isospin == 1.5 && orbital == 0 && Pud == 1 && Puu == 1) || (spin == 1.5 && isospin == 1.5 && orbital == 0 && Pud == 1 && Pdd == 1) || (spin == 1.5 && orbital == 0 && Puuu == 1) || (spin == 1.5 && orbital == 0 && Pddd == 1)))
            stateFactor *= pow(lightBaryonWeight(9.0 / 4.0, Nd), gate((spin == 2.5 && isospin == 1.5 && orbital == 2 && Pud == 1 && Puu == 1) || (spin == 2.5 && isospin == 1.5 && orbital == 2 && Pud == 1 && Pdd == 1) || (spin == 2.5 && orbital == 2 && Puuu == 1) || (spin == 2.5 && orbital == 2 && Pddd == 1)))
            stateFactor *= pow(baryonState3StrangeWeight, gate(spin == 1.5 && isospin == 0.0 && orbital == 2 && Pud == 1 && Pus == 1))
            stateFactor *= pow((strangeBaryonWeight * 3.0), gate(spin == 0.5 && isospin == 1.0 && orbital == 0 && Pud == 1 && Pus == 1))
            stateFactor *= pow(baryonState3StrangeWeight, gate(spin == 2.5 && isospin == 1.0 && orbital == 2 && Pud == 1 && Pus == 1))
            stateFactor *= pow(5.0 * root3, gate(spin == 0.5 && orbital == 0 && Pus == 1 && Psc == 1 && asymmetry == 0.0))
            stateFactor *= pow(3.0 * 3.0 * root6, gate(spin == 0.5 && orbital == 0 && Pds == 1 && Psc == 1 && asymmetry == 0.0))
            stateFactor *= pow(3.0 * root10 / 2.0, gate(spin == 1.5 && orbital == 0 && Pus == 1 && Psc == 1))
            stateFactor *= pow((3.0 * 3.0 * baseB * baseC) / 5.0, gate(spin == 0.5 && orbital == 0 && Psc == 1 && Pss == 1))
            stateFactor *= pow((strangeBaryonWeight * 3.0), gate(spin == 0.5 && orbital == 0 && Pus == 1 && Puu == 1))
            stateFactor *= pow((strangeBaryonWeight * 3.0), gate(spin == 0.5 && orbital == 0 && Pds == 1 && Pdd == 1))
            stateFactor *= pow(baryonState3StrangeWeight, gate(spin == 2.5 && orbital == 2 && Pus == 1 && Puu == 1))
            stateFactor *= pow(baryonState3StrangeWeight, gate(spin == 2.5 && orbital == 2 && Pds == 1 && Pdd == 1))
            stateFactor *= pow(10.0 * root6, gate(spin == 0.5 && orbital == 0 && Pus == 1 && Psc == 1 && asymmetry == 1.0))
            stateFactor *= pow(4.0 * root10, gate(spin == 0.5 && orbital == 0 && Pds == 1 && Psc == 1 && asymmetry == 1.0))
        case 4:
            stateFactor *= pow(3.0 * baseB, gate(spin == 1.5 && Pus == 1 && Psc == 1))
            stateFactor *= pow(4.0 * baseB * baseC, gate(spin == 2.5 && Pus == 1 && Psc == 1 && asymmetry == 0.0))
            stateFactor *= pow(5.0 * baseC / 3.0, gate(spin == 0.5 && Pss == 1 && Psc == 1))
            stateFactor *= pow(3.0 * 4.0 * root6, gate(spin == 2.5 && orbital == 0 && Pus == 1 && Psc == 1 && asymmetry == 1.0))
        case 5:
            stateFactor *= pow(5.0 * baseB * root2 / 6.0, gate(spin == 1.5 && Psc == 1.0 && Pss == 1))
        default:
            stateFactor = 1
        }
    }

    return flavorCorrection(c) * positiveExponentCorrection(c) * stateOneFlavorCorrection(c) * stateOneFlavorSpinCorrection(c) * stateOneSpecificExponentCorrection(c) * stateFactor
}

// Isolated positive exponent corrections; state-local, exponent only.
// State 1: shared flavor-only exponent corrections.
// State 1: spin-dependent exponent corrections within flavor domains.
// State 1: selected remaining configuration exponent corrections.
func stateOneSpecificExponentCorrection(_ c: DecayConfiguration) -> Double {
    guard c.state == 1 else { return 1.0 }

    if c.Q == 2 {
        if c.Pud == 1 && c.S == 0 && c.I == 1 && c.cp == -1 { return 1e-9 }
        if c.Pud == 1 && c.S == 0 && c.I == 0 { return 1e-11 }
        if c.Pds == 1 && c.S == 0 && c.cp == 1 { return 1e-3 }
    } else if c.Q == 3 {
        if c.Psss == 1 { return 1e-2 }
        if c.Fb == 1 && c.Nu + c.Nd == 2 && c.S == 0.5 && c.I == 1 {
            return 1e-11
        }
        if c.Psb == 1 && c.L == 1 { return 1e-8 }
        if c.Nu + c.Nd == 2 && c.S == 0.5 && c.I == 1 &&
           (c.Fc == 1 || (c.Ns == 1 && c.Pud == 1)) {
            return 1e-10
        }
    }
    return 1.0
}

func stateOneFlavorSpinCorrection(_ c: DecayConfiguration) -> Double {
    guard c.state == 1 else { return 1.0 }

    if c.Q == 2 {
        if c.Pud == 1 && c.S > 0 { return 1e-15 }
        if (c.Pus == 1 || c.Pds == 1) && c.S == 1 { return 1e-15 }
        if c.Pdc == 1 && c.S == 1 { return 1e-8 }
        if (c.Pcc == 1 || c.Pbb == 1) && c.S == 0 { return 1e-2 }
    } else if c.Q == 3 {
        if c.Nu + c.Nd == 3 && c.S == 1.5 { return 1e-27 }
        if c.Nu + c.Nd + c.Ns == 3 && c.Nu + c.Nd > 0 &&
           c.Ns > 0 && c.S == 1.5 { return 1e-12 }
        if (c.Fc == 1 || c.Fb == 1) && c.S == 1.5 { return 1e-10 }
    }
    return 1.0
}

func stateOneFlavorCorrection(_ c: DecayConfiguration) -> Double {
    guard c.state == 1 else { return 1.0 }

    if c.Q == 2 {
        if c.Pud == 1 { return 1e-11 }
        if c.Pss == 1 { return 1e-13 }
        if c.Pcc == 1 || c.Pbb == 1 { return 1e-8 }
    } else if c.Q == 3 {
        if c.Nu + c.Nd + c.Ns == 3 && c.Nu + c.Nd > 0 && c.Ns > 0 {
            return 1e-2
        }
    }
    return 1.0
}

func positiveExponentCorrection(_ c: DecayConfiguration) -> Double {
    switch (c.Q, c.state) {
    case (2, 2):
        if c.Pbb == 1 { return 1e4 }
        if c.Pcc == 1 { return 1e2 }
        if c.Psb == 1 { return 1e2 }
        if c.Psc == 1 && c.L == 1 { return 1e2 }
    case (2, 3):
        if c.Pbb == 1 { return 1e4 }
        if c.Pcc == 1 { return 1e1 }
    case (3, 2):
        if c.Psss == 1 { return 1e2 }
    case (3, 3):
        if c.Fc == 1 { return 1e1 }
        if c.Fb == 1 && c.S > 0.5 { return 1e2 }
    default: break
    }
    return 1.0
}

func flavorCorrection(_ c: DecayConfiguration) -> Double {
    let heavy = c.Fc == 1 || c.Fb == 1
    let strange = c.Fs == 1

    switch (c.Q, c.state) {
    // Mesons
    case (2, 6):
        return heavy ? 1e-11 : 1e-27

    case (2, 5):
        if c.Pcc == 1 { return 1e-12 * 37.0 }
        if c.Pbb == 1 { return 1e-12 * 24.0 }
        return 1e-12

    case (2, 4):
        if c.Puc == 1 { return 1e-12 * 19.56 }
        if c.Pcc == 1 { return 1e-12 * 30.56 }
        if c.Pbb == 1 { return 1e-12 * 44.0 }
        return heavy ? 1e-12 : 1e-16

    case (2, 3), (2, 2):
        if c.state == 3 && c.Pss == 1 { return 1e-16 * 14.58 }
        if heavy   { return 1e-12 }
        if strange { return 1e-16 }
        return 1e-27

    // Baryons
    case (3, 5):
        return 1e-11

    case (3, 4):
        if c.Pss == 1 && c.Nu + c.Nd == 1 { return 1e-16 * (strangeBaryonWeight * 20.0) }
        if c.Pud == 1 && c.Ns == 1 { return 1e-16 * 7.91 }
        return heavy ? 1e-11 : 1e-16

    case (3, 3):
        if c.Pss == 1 && c.Nu + c.Nd == 1 {
            return 1e-16 * (10.0 * baryonState3StrangeWeight)
        }
        if c.Psss == 1 { return 1e-16 * 34.43 }
        if heavy   { return 1e-12 }
        if strange { return 1e-16 }
        return 1e-27

    case (3, 2):
        if c.Pss == 1 && c.Nu + c.Nd == 1 { return 1e-16 * (strangeBaryonWeight * 60.0) }
        if heavy   { return 1e-11 }
        if strange { return 1e-16 }
        return 1e-27

    default:
        return 1.0
    }
}

// MARK: - Full lifetime prediction

func predictedDecay(hadron: Hadron) -> (Double, Double) {
    let ΔE = deltaEbase(for: hadron.quarks)
    guard ΔE.isFinite, ΔE > 0 else { return (1.0, 1.0) }

    let N = 1 // Number of Neutrons (original setting)
    let P = 1 // Number of Protons (original setting)
    let κ = pow(9.83e-11, gate(N != P))

    let configuration = DecayConfiguration(hadron: hadron)
    let referenceLifetime = κ * (h / ΔE)

    return (referenceLifetime, stateDecay(configuration))
}

// --- Run Predictions ---
var totalError = 0.0

// Generate chart data
var validCount = 0
var configurationErrors: [Int: [Int: [Double]]] = [:]

for (i, hadron) in hadrons.enumerated() {
    guard hadron.decayTime.isFinite,
          hadron.decayTime > 0 else {
        continue
    }

//    if hadron.quarks.count == 2 && hadron.state == 4 {
        let (referenceLifetime, stateDecay) = predictedDecay(hadron: hadron)
        let prediction = referenceLifetime * stateDecay
        guard prediction.isFinite,
              prediction > 0 else {
            continue
        }

        let err = ((prediction - hadron.decayTime)
                   / hadron.decayTime) * 100.0

        let correction = hadron.decayTime / referenceLifetime

        print("\(hadron.name.padding(toLength: 16, withPad: " ", startingAt: 0)) | Obs: \(String(format: "%12.5e", hadron.decayTime)) | Pred: \(String(format: "%12.5e", prediction)) | correction: \(String(format: "%.8e", correction)) | spin: \(hadron.spin) | isospin: \(hadron.isospin) | Q: \(hadron.quarks.count) | orbital: \(hadron.orbital) | asymmetry: \(hadron.asymmetry) | state: \(hadron.state) | quarks: \(hadron.quarks) | charge: \(hadron.charge) | cp: \(hadron.cp) | Δ%: \(String(format: "%+.5e", err))")

        totalError += abs(err)
        configurationErrors[hadron.quarks.count, default: [:]][hadron.state, default: []].append(abs(err))
        validCount += 1
//    }

}

let mape = validCount > 0
    ? totalError / Double(validCount)
    : Double.nan

print("Valid particles: \(validCount)")
print("MAPE: \(mape)%")

